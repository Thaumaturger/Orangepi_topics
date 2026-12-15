// llama-pp-stage: run a gemma4 model as two pipeline stages in two processes (or on two boards) over TCP.
//
//   last stage (e.g. node2):  llama-pp-stage --role last  -m model.gguf -s S -N n_layer --listen 0.0.0.0:9000 [--n-seq 32] [-t 8]
//   first stage (e.g. node1): llama-pp-stage --role first -m model.gguf -s S --next 10.0.0.2:9000 --ref ref.bin
//                                            [--configs 1x1,2x2,8x2] [-n 32] [--n-seq 32] [-t 8] [--no-verify]
//                                            [--ctx-seq 256] [--prefix N] [--distinct]
//   middle stage (3+ stages):  llama-pp-stage --role mid -m model.gguf -s A -e B --listen host:port --next host:port
//                              [--stage-id 1] [--n-seq 32] [--ctx-seq 256] [-t 8]
//                              runs layers [A, B), forwards the hidden state to --next and passes the replies back;
//                              its compute time goes back in pp_rsp.t_mid_ms[stage-id - 1], so the first stage can
//                              print every stage's busy fraction (stage-id 1..3 in chain order)
// all roles also take [--kv-type f16|q8_0|q4_0] [--no-kvu] [--mmap]
// --prof    : (any role) per-layer compute time of this stage, printed as "[prof <role> gen|prefill seg K] ..." lines
//             at every KV reset (O6, 6.34; see prof_cb)
// --mtp F   : (last stage) load the Gemma 4 MTP drafter F (gemma4-assistant) next to layers [S, N); it shares the KV of
//             the last two target layers and reads the target's final hidden state, so it can only live on the last
//             stage. The last stage then also loads token_embd (the drafter embeds tokens with it; LLAMA_PP_TOK_EMBD)
// --spec RxM[dN][,..] --prompts F [--draft N] [-n G]: (first stage) speculative decoding through the pipeline (O1);
//             dN overrides --draft for one config (e.g. 1x1d0,1x1d3,2x2d3).
//             The prompts of F (one per line, wrapped in the Gemma 4 chat template) run in waves of R sequences,
//             split into M micro-batches. Every step sends, per sequence, the last token plus the N drafts the last
//             stage returned before (N + 1 rows at consecutive positions). The last stage takes the argmax of every
//             row, accepts the drafts up to the first mismatch, removes the rejected rows from its KV, runs the
//             drafter N times from the last accepted row and returns the accepted tokens and the new drafts; the
//             first stage removes the rejected rows from its own KV. --draft 0 runs the same loop without drafts
//             (the baseline). Greedy; a sequence stops at G tokens or at an end-of-generation token.
// --kv-type : KV cache element type (default f16)
// --no-kvu  : one KV stream per sequence instead of one unified KV buffer
// --mmap    : load with mmap instead of direct I/O; tensors that are not repacked (the token embedding table)
//             then stay in the page cache, so only the rows that are used take memory
// --prefix N: every sequence starts with the same N-token prefix (filled once on sequence 0, then copied with
//             llama_memory_seq_cp on both stages), so generation runs with an N-token context per sequence
// --distinct: with --prefix, every sequence gets its own N-token prefix computed through both stages (its own
//             KV cells, like separate conversations). Sequences are filled incrementally: with configs in
//             ascending R, a config only fills the sequences the previous one did not have, and the previous
//             config's prompt and generation are removed with llama_memory_seq_rm(-1, N, -1)
// --serve   : (first stage) instead of --configs, users arrive over time and are scheduled continuously:
//             every batch holds one decode token for each ready user of one group plus a chunk of new users'
//             prompts (chunked prefill); see serve_main for the options (--trace --policies --warm ...)
//
// The first stage runs layers [0, S) and sends the hidden state (fp32, n_tokens x n_embd) plus per-row
// (pos, seq_id, output) to the last stage, which runs layers [S, N) + lm head and returns either logits rows
// (verification) or argmax tokens of the rows marked as output.
//
// verify pass (one sequence): replay the tokens of a reference produced by llama-stage-test --mode ref and
//                             compare every returned logits row with the single-model reference
// config RxM                : R sequences (same prompt), split into M micro-batches of R/M sequences;
//                             micro-batch i+1 runs on the first stage while micro-batch i runs on the last stage

#include "llama.h"
#include "../../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (MTP drafter)

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <deque>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static const uint32_t PP_MAGIC = 0x32535050; // "PPS2"

enum pp_msg_type : uint32_t {
    PP_BATCH    = 1, // payload: n_tokens x n_embd floats, then n_tokens x pp_row
    PP_RESET    = 2, // clear the KV cache (all sequences)
    PP_QUIT     = 3, // close this connection
    PP_SHUTDOWN = 4, // close and exit the server
    PP_SEQCP    = 5, // copy sequence 0 to sequences 1..n_tokens-1 (shared prefix), no payload
    PP_SEQRM    = 6, // remove every sequence's cells at positions >= n_tokens, no payload (n_rows -1 on failure)
    PP_SEQFREE  = 7, // remove all cells of sequence n_tokens (a user left, --serve), no payload, reply n_rows 0
};

#pragma pack(push, 1)
struct pp_req {
    uint32_t magic;
    uint32_t type;
    int32_t  n_tokens;
    int32_t  n_embd;
    int32_t  want_logits; // 1: return logits of the output rows, 0: return argmax token of the output rows
};
struct pp_row {
    int32_t pos;
    int32_t seq;
    int32_t out;
};
struct pp_rsp {
    uint32_t magic;
    int32_t  n_rows;      // number of output rows
    int32_t  n_vocab;     // 0 when tokens are returned
    float    t_compute_ms;
    float    t_mid_ms[3]; // compute time of middle stages 1..3 for this request (0 when absent)
};
#pragma pack(pop)

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static long rss_mib() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) return std::atol(line.c_str() + 6) / 1024;
    }
    return -1;
}

static void die(const char * msg) {
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}

static bool send_all(int fd, const void * buf, size_t n) {
    const char * p = (const char *) buf;
    while (n > 0) {
        const ssize_t k = send(fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) return false;
        p += k; n -= (size_t) k;
    }
    return true;
}

static bool recv_all(int fd, void * buf, size_t n) {
    char * p = (char *) buf;
    while (n > 0) {
        const ssize_t k = recv(fd, p, n, 0);
        if (k <= 0) return false;
        p += k; n -= (size_t) k;
    }
    return true;
}

static void set_nodelay(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

static void split_hostport(const std::string & s, std::string & host, std::string & port) {
    const size_t c = s.rfind(':');
    if (c == std::string::npos) die("expected host:port");
    host = s.substr(0, c);
    port = s.substr(c + 1);
}

// KV cache element type by name (K and V use the same type; quantized V needs flash attention, which is on by default)
static ggml_type kv_type_from_name(const std::string & s) {
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    fprintf(stderr, "unknown --kv-type %s (f16, q8_0, q4_0)\n", s.c_str());
    exit(1);
}

struct opts_t {
    std::string role, model, listen = "0.0.0.0:9000", next, ref, configs = "1x1";
    int split = -1, end = -1, stage_id = 1, n_layer = -1, n_gen = 32, n_threads = 8, n_seq = 32, n_ctx_seq = 256;
    int prefix = 0; // > 0: every sequence starts with the same prefix of this many tokens (filled once, then copied)
    bool distinct = false; // with prefix: each sequence gets its own prefix (own KV cells) instead of a copy
    std::string kv_type = "f16";
    bool kv_unified = true;
    bool mmap = false;
    bool verify = true;
    // --serve: users arrive over time (continuous batching, chunked prefill); see serve_main
    bool serve = false;
    std::string trace, events, policies = "mix48";
    int warm = 0, warm_prefix = 0, groups = 3, inflight = 0;
    bool warm_shared = false;
    double duration = 0.0;
    // O1: speculative decoding with the Gemma 4 MTP drafter
    std::string mtp, spec, prompts;
    int n_draft = 3;
    // O6: per-layer timing of this stage's graph (see prof_cb)
    bool prof = false;
};

// ------------------------------------------------------------------ O6: per-layer timing (--prof)
// The ggml scheduler asks the eval callback about every graph node. Answering true for the layer outputs
// (l_out-<il>), the stage's first attn_norm and the stage output (pp_hidden / result_output) splits the graph
// there and reports each node when it has been computed; the time between two reports is the time of one layer.
// Totals are kept separately for generation batches (one row per sequence) and prefill batches (a sequence with
// several rows; O1 speculative steps count here too) and printed at every KV reset ("seg" counts resets, so the
// lines of the stages line up). pre = decode start -> first attn_norm (graph setup, inputs, embedding lookup),
// tail = last layer -> stage output (output norm + LM head on the last stage), post = stage output -> decode return.
struct prof_t {
    bool on = false;
    int ph = 0, seg = 0;
    std::string first_name;
    double t_last = 0.0;
    std::vector<double> lt[2];
    double pre[2] = { 0.0, 0.0 }, tail[2] = { 0.0, 0.0 }, post[2] = { 0.0, 0.0 }, wall[2] = { 0.0, 0.0 };
    long n_dec[2] = { 0, 0 }, n_tok[2] = { 0, 0 };
};
static prof_t g_prof;

static bool prof_cb(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    const char * nm = t->name;
    const bool is_layer = strncmp(nm, "l_out-", 6) == 0;
    if (ask) return is_layer || g_prof.first_name == nm || strcmp(nm, "pp_hidden") == 0 || strcmp(nm, "result_output") == 0;
    const double now = now_s();
    const double dt  = now - g_prof.t_last;
    g_prof.t_last = now;
    const int ph = g_prof.ph;
    if (is_layer) {
        const int il = std::atoi(nm + 6);
        if (il >= 0) {
            if ((int) g_prof.lt[ph].size() <= il) g_prof.lt[ph].resize(il + 1, 0.0);
            g_prof.lt[ph][il] += dt;
        }
    } else if (g_prof.first_name == nm) {
        g_prof.pre[ph] += dt;
    } else {
        g_prof.tail[ph] += dt;
    }
    return true;
}

static int prof_decode(llama_context * c, const llama_batch & b) {
    if (!g_prof.on) return llama_decode(c, b);
    int ph = 0;
    std::map<int, int> rows_per_seq;
    for (int i = 0; i < b.n_tokens && !ph; ++i) if (++rows_per_seq[b.seq_id[i][0]] > 1) ph = 1;
    g_prof.ph = ph;
    const double t0 = now_s();
    g_prof.t_last = t0;
    const int r = llama_decode(c, b);
    const double t1 = now_s();
    g_prof.post[ph] += t1 - g_prof.t_last;
    g_prof.wall[ph] += t1 - t0;
    g_prof.n_dec[ph]++;
    g_prof.n_tok[ph] += b.n_tokens;
    return r;
}

static void prof_dump(const char * role) {
    if (!g_prof.on) return;
    for (int ph = 0; ph < 2; ++ph) {
        if (g_prof.n_dec[ph] > 0) {
            printf("[prof %s %s seg %d] n_dec %ld n_tok %ld wall %.4f pre %.4f tail %.4f post %.4f layers", role,
                   ph ? "prefill" : "gen", g_prof.seg, g_prof.n_dec[ph], g_prof.n_tok[ph], g_prof.wall[ph], g_prof.pre[ph],
                   g_prof.tail[ph], g_prof.post[ph]);
            for (size_t il = 0; il < g_prof.lt[ph].size(); ++il) {
                if (g_prof.lt[ph][il] > 0.0) printf(" %zu:%.4f", il, g_prof.lt[ph][il]);
            }
            printf("\n");
        }
        g_prof.lt[ph].clear();
        g_prof.pre[ph] = g_prof.tail[ph] = g_prof.post[ph] = g_prof.wall[ph] = 0.0;
        g_prof.n_dec[ph] = g_prof.n_tok[ph] = 0;
    }
    g_prof.seg++;
    fflush(stdout);
}

static llama_model * load_stage(const opts_t & o, int a, int b, const char * name) {
    llama_model_params mp = llama_model_default_params();
    mp.load_mode   = o.mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_DIRECT_IO;
    mp.layer_start = a;
    mp.layer_end   = b;
    const double t0 = now_s();
    llama_model * m = llama_model_load_from_file(o.model.c_str(), mp);
    if (!m) die("failed to load model");
    printf("[load] %s layers [%d, %d)  %.1f s  rss %ld MiB\n", name, a, b, now_s() - t0, rss_mib());
    fflush(stdout);
    return m;
}

static llama_context_params ctx_params(const opts_t & o, bool embeddings) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) (o.n_seq * o.n_ctx_seq);
    cp.n_batch         = std::min<uint32_t>(cp.n_ctx, 8192);
    cp.n_ubatch        = 512;
    cp.n_seq_max       = (uint32_t) o.n_seq;
    cp.n_threads       = o.n_threads;
    cp.n_threads_batch = o.n_threads;
    cp.embeddings      = embeddings;
    cp.pooling_type    = LLAMA_POOLING_TYPE_NONE;
    // unified KV: lets llama.cpp put all sequences of a micro-batch in one ubatch (split_simple).
    // without it, embeddings=true (first stage) makes the KV cache split the batch one sequence per
    // ubatch (split_seq), so a batch of K sequences costs K single-token passes (see 6.8_pipeline_sweep.md).
    // --no-kvu (one KV stream per sequence) needs llama-context-embd-all.patch, which keeps split_seq for
    // non-causal attention and pooling only
    cp.kv_unified      = o.kv_unified;
    // sliding-window layers keep n_swa cells per sequence, as llama-server does (the library default is full size)
    cp.swa_full        = false;
    cp.type_k          = kv_type_from_name(o.kv_type);
    cp.type_v          = cp.type_k;
    return cp;
}

static llama_context * make_ctx(const opts_t & o, llama_model * m, bool embeddings, int il_first) {
    llama_context_params cp = ctx_params(o, embeddings);
    if (o.prof) {
        g_prof.on         = true;
        g_prof.first_name = "attn_norm-" + std::to_string(il_first);
        cp.cb_eval        = prof_cb;
        cp.cb_eval_user_data = nullptr;
    }
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) die("failed to create context");
    printf("[ctx] n_ctx %u, n_batch %u, n_seq_max %u, kv_unified %d, swa_full %d, kv %s, load %s, rss %ld MiB\n",
           cp.n_ctx, cp.n_batch, cp.n_seq_max, (int) cp.kv_unified, (int) cp.swa_full, o.kv_type.c_str(),
           o.mmap ? "mmap" : "dio", rss_mib());
    fflush(stdout);
    return c;
}

static int argmax(const float * v, int n) {
    return (int) (std::max_element(v, v + n) - v);
}

// ------------------------------------------------------------------ last stage (server)

static int run_last(const opts_t & o) {
    if (o.split <= 0 || o.n_layer <= o.split) die("last stage needs -s S and -N n_layer with S < N");
    // the MTP drafter embeds its input tokens with the target's token_embd, which a later stage does not load otherwise
    if (!o.mtp.empty()) setenv("LLAMA_PP_TOK_EMBD", "1", 1);
    llama_model * m = load_stage(o, o.split, o.n_layer, "last");
    llama_context * c = make_ctx(o, m, false, o.split);
    const int n_embd  = llama_model_n_embd(m);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
    const int n_max   = std::min(o.n_seq * o.n_ctx_seq, 8192); // largest batch accepted (= n_batch)

    // O1: MTP drafter context against this stage's context (shares the KV of target layers n_layer-2 / n_layer-1)
    llama_model     * md = nullptr;
    llama_context   * cd = nullptr;
    llama_batch_ext * bd = nullptr;
    int n_embd_h = 0, n_vocab_d = 0;
    if (!o.mtp.empty()) {
        llama_model_params mp = llama_model_default_params();
        mp.load_mode = o.mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_DIRECT_IO;
        md = llama_model_load_from_file(o.mtp.c_str(), mp);
        if (!md) die("failed to load the MTP drafter");
        llama_context_params cp = ctx_params(o, false);
        cp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = c;
        cp.n_rs_seq  = 0;
        cd = llama_init_from_model(md, cp);
        if (!cd) die("failed to create the MTP context");
        if (llama_get_ctx_other(cd) != c) die("MTP context does not share the target KV");
        llama_set_embeddings_nextn(c,  true, /*masked*/ true);
        llama_set_embeddings_nextn(cd, true, /*masked*/ true);
        bd        = llama_batch_ext_init(cd);
        n_embd_h  = llama_model_n_embd_out(md);
        n_vocab_d = llama_vocab_n_tokens(llama_model_get_vocab(md));
        if (n_embd_h != llama_model_n_embd_out(m)) die("drafter hidden width differs from the target");
        printf("[last] MTP drafter %s: n_embd_h %d, n_vocab %d, n_layer_nextn %d, rss %ld MiB\n", o.mtp.c_str(), n_embd_h,
               n_vocab_d, (int) llama_model_n_layer_nextn(md), rss_mib());
        fflush(stdout);
    }
    std::map<int, std::vector<int32_t>> drafts; // per sequence: the drafts returned last time (verified on the next batch)
    long st_steps = 0, st_drafted = 0, st_accepted = 0;
    double st_t_tgt = 0.0, st_t_dft = 0.0;

    std::string host, port;
    split_hostport(o.listen, host, port);
    const int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t) std::atoi(port.c_str()));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) die("bad listen address");
    if (bind(ls, (sockaddr *) &addr, sizeof(addr)) != 0) die("bind failed");
    if (listen(ls, 1) != 0) die("listen failed");
    printf("[last] listening on %s (n_embd %d, n_vocab %d)\n", o.listen.c_str(), n_embd, n_vocab);
    fflush(stdout);

    llama_batch b = llama_batch_init(n_max, n_embd, 1);
    std::vector<float>   embd;
    std::vector<pp_row>  rows;
    std::vector<float>   out_f;
    std::vector<int32_t> out_t;

    bool running = true;
    while (running) {
        const int fd = accept(ls, nullptr, nullptr);
        if (fd < 0) continue;
        set_nodelay(fd);
        printf("[last] client connected\n");
        fflush(stdout);
        pp_req rq;
        while (recv_all(fd, &rq, sizeof(rq))) {
            if (rq.magic != PP_MAGIC) { fprintf(stderr, "bad magic\n"); break; }
            if (rq.type == PP_RESET) {
                prof_dump("last");
                if (st_steps > 0) {
                    printf("[last] spec stats: steps %ld, drafted %ld, accepted %ld (%.3f), target %.1f s, drafter %.1f s\n", st_steps,
                           st_drafted, st_accepted, st_drafted ? (double) st_accepted / st_drafted : 0.0, st_t_tgt, st_t_dft);
                    fflush(stdout);
                }
                st_steps = st_drafted = st_accepted = 0; st_t_tgt = st_t_dft = 0.0;
                drafts.clear();
                llama_memory_clear(llama_get_memory(c), true);
                pp_rsp rs = { PP_MAGIC, 0, 0, 0.0f, { 0.0f, 0.0f, 0.0f } };
                send_all(fd, &rs, sizeof(rs));
                continue;
            }
            if (rq.type == PP_SEQCP) {
                for (int s = 1; s < rq.n_tokens; ++s) llama_memory_seq_cp(llama_get_memory(c), 0, s, -1, -1);
                pp_rsp rs = { PP_MAGIC, 0, 0, 0.0f, { 0.0f, 0.0f, 0.0f } };
                send_all(fd, &rs, sizeof(rs));
                continue;
            }
            if (rq.type == PP_SEQRM) {
                const bool ok = llama_memory_seq_rm(llama_get_memory(c), -1, rq.n_tokens, -1);
                pp_rsp rs = { PP_MAGIC, ok ? 0 : -1, 0, 0.0f, { 0.0f, 0.0f, 0.0f } };
                send_all(fd, &rs, sizeof(rs));
                continue;
            }
            if (rq.type == PP_SEQFREE) {
                if (!llama_memory_seq_rm(llama_get_memory(c), rq.n_tokens, -1, -1)) fprintf(stderr, "seq_free %d failed\n", rq.n_tokens);
                pp_rsp rs = { PP_MAGIC, 0, 0, 0.0f, { 0.0f, 0.0f, 0.0f } };
                send_all(fd, &rs, sizeof(rs));
                continue;
            }
            if (rq.type == PP_QUIT) break;
            if (rq.type == PP_SHUTDOWN) { running = false; break; }
            if (rq.type != PP_BATCH || rq.n_embd != n_embd || rq.n_tokens <= 0 || rq.n_tokens > n_max) {
                fprintf(stderr, "bad request\n");
                break;
            }
            const int n = rq.n_tokens;
            embd.resize((size_t) n * n_embd);
            rows.resize(n);
            if (!recv_all(fd, embd.data(), embd.size() * sizeof(float))) break;
            if (!recv_all(fd, rows.data(), rows.size() * sizeof(pp_row))) break;

            const double t0 = now_s();
            b.n_tokens = n;
            memcpy(b.embd, embd.data(), embd.size() * sizeof(float));
            int n_out = 0;
            for (int i = 0; i < n; ++i) {
                b.pos[i] = rows[i].pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = rows[i].seq; b.logits[i] = rows[i].out ? 1 : 0;
                n_out += rows[i].out ? 1 : 0;
            }
            if (prof_decode(c, b) != 0) { fprintf(stderr, "decode failed\n"); break; }

            if (rq.want_logits >= 2) {
                // O1 speculative step: per sequence (in order of appearance) the output rows are the last token and the
                // drafts sent with it; reply per sequence [n_acc + 1, accepted tokens (N + 1, -1 padded), N new drafts]
                const int N = rq.want_logits - 2, stride = 2 * N + 2;
                if (N > 0 && !cd) { fprintf(stderr, "speculative request without --mtp\n"); break; }
                std::vector<int> seqs;
                std::map<int, std::vector<int>> orow;
                for (int i = 0; i < n; ++i) {
                    if (!rows[i].out) continue;
                    if (!orow.count(rows[i].seq)) seqs.push_back(rows[i].seq);
                    orow[rows[i].seq].push_back(i);
                }
                const int S = (int) seqs.size();
                out_t.assign((size_t) S * stride, -1);
                std::vector<llama_token> tok(S);
                std::vector<llama_pos>   pos0(S);
                std::vector<float>       h((size_t) S * std::max(n_embd_h, 1));
                for (int si = 0; si < S; ++si) {
                    const int s = seqs[si];
                    const auto & R = orow[s];
                    const int k = (int) R.size() - 1; // drafts carried by this batch
                    const auto & dr = drafts[s];
                    int32_t * o_ = &out_t[(size_t) si * stride];
                    int a = 0;
                    o_[1] = argmax(llama_get_logits_ith(c, R[0]), n_vocab);
                    while (a < k && a < (int) dr.size() && dr[a] == o_[1 + a]) {
                        ++a;
                        o_[1 + a] = argmax(llama_get_logits_ith(c, R[a]), n_vocab);
                    }
                    o_[0] = a + 1;
                    if (a < k && !llama_memory_seq_rm(llama_get_memory(c), s, rows[R[a]].pos + 1, -1)) {
                        fprintf(stderr, "spec seq_rm failed\n");
                    }
                    st_drafted += k; st_accepted += a;
                    tok[si]  = o_[1 + a];
                    pos0[si] = rows[R[a]].pos + 1;
                    if (N > 0) memcpy(&h[(size_t) si * n_embd_h], llama_get_embeddings_nextn_ith(c, R[a]), sizeof(float) * n_embd_h);
                }
                const double t1 = now_s();
                st_t_tgt += t1 - t0;
                // N drafter passes; every draft of a sequence sits at the same position pos0 (the drafter only reads the KV)
                for (int step = 0; step < N; ++step) {
                    llama_batch_ext_clear(bd);
                    for (int si = 0; si < S; ++si) {
                        const int idx = llama_batch_ext_add_token(bd, seqs[si], tok[si]);
                        if (idx != si) die("drafter batch add failed");
                        llama_batch_ext_set_pos(bd, idx, &pos0[si]);
                        llama_batch_ext_set_output_logits(bd, idx, true);
                        llama_batch_ext_set_embd_state(bd, idx, { &h[(size_t) si * n_embd_h], 1, (size_t) n_embd_h });
                    }
                    if (llama_process(cd, LLAMA_PROCESS_TYPE_DECODE, bd) != 0) die("drafter decode failed");
                    for (int si = 0; si < S; ++si) {
                        tok[si] = argmax(llama_get_logits_ith(cd, si), n_vocab_d);
                        out_t[(size_t) si * stride + N + 2 + step] = tok[si];
                        memcpy(&h[(size_t) si * n_embd_h], llama_get_embeddings_nextn_ith(cd, si), sizeof(float) * n_embd_h);
                    }
                }
                for (int si = 0; si < S; ++si) {
                    drafts[seqs[si]].assign(out_t.begin() + (size_t) si * stride + N + 2, out_t.begin() + (size_t) (si + 1) * stride);
                }
                st_t_dft += now_s() - t1;
                st_steps++;
                pp_rsp rs = { PP_MAGIC, (int32_t) out_t.size(), 0, (float) ((now_s() - t0) * 1000.0), { 0.0f, 0.0f, 0.0f } };
                if (!send_all(fd, &rs, sizeof(rs)) || !send_all(fd, out_t.data(), out_t.size() * sizeof(int32_t))) break;
                continue;
            }

            pp_rsp rs = { PP_MAGIC, n_out, rq.want_logits ? n_vocab : 0, 0.0f, { 0.0f, 0.0f, 0.0f } };
            if (rq.want_logits) {
                out_f.resize((size_t) n_out * n_vocab);
                for (int i = 0, j = 0; i < n; ++i) {
                    if (rows[i].out) memcpy(&out_f[(size_t) j++ * n_vocab], llama_get_logits_ith(c, i), sizeof(float) * n_vocab);
                }
            } else {
                out_t.resize(n_out);
                for (int i = 0, j = 0; i < n; ++i) {
                    if (rows[i].out) out_t[j++] = argmax(llama_get_logits_ith(c, i), n_vocab);
                }
            }
            rs.t_compute_ms = (float) ((now_s() - t0) * 1000.0);
            bool ok = send_all(fd, &rs, sizeof(rs));
            ok = ok && (rq.want_logits ? send_all(fd, out_f.data(), out_f.size() * sizeof(float))
                                       : send_all(fd, out_t.data(), out_t.size() * sizeof(int32_t)));
            if (!ok) break;
        }
        close(fd);
        prof_dump("last");
        printf("[last] client disconnected\n");
        fflush(stdout);
    }
    close(ls);
    llama_batch_free(b);
    if (bd) llama_batch_ext_free(bd);
    if (cd) llama_free(cd);
    if (md) llama_model_free(md);
    llama_free(c);
    llama_model_free(m);
    return 0;
}

// ------------------------------------------------------------------ first stage (client)

struct ref_t {
    int32_t n_vocab = 0, n_layer = 0, n_embd = 0;
    std::vector<int32_t> prompt, gen;
    std::vector<float>   L, G;
};

static ref_t load_ref(const std::string & path) {
    ref_t r;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) die("cannot read ref file");
    int32_t hdr[5];
    if (fread(hdr, sizeof(hdr), 1, f) != 1) die("bad ref file");
    r.n_vocab = hdr[0]; r.n_layer = hdr[3]; r.n_embd = hdr[4];
    r.prompt.resize(hdr[1]); r.gen.resize(hdr[2]);
    r.L.resize((size_t) hdr[1] * hdr[0]); r.G.resize((size_t) hdr[2] * hdr[0]);
    bool ok = fread(r.prompt.data(), 4, r.prompt.size(), f) == r.prompt.size() &&
              fread(r.gen.data(),    4, r.gen.size(),    f) == r.gen.size() &&
              fread(r.L.data(),      4, r.L.size(),      f) == r.L.size() &&
              fread(r.G.data(),      4, r.G.size(),      f) == r.G.size();
    fclose(f);
    if (!ok) die("truncated ref file");
    return r;
}

static int connect_to(const std::string & hp) {
    std::string host, port;
    split_hostport(hp, host, port);
    addrinfo hints = {}, * res = nullptr;
    hints.ai_family = AF_INET; hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0) die("cannot resolve next stage");
    int fd = -1;
    for (int attempt = 0; attempt < 900 && fd < 0; ++attempt) { // wait up to ~15 min for the last stage to load
        fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (connect(fd, res->ai_addr, res->ai_addrlen) != 0) { close(fd); fd = -1; sleep(1); }
    }
    freeaddrinfo(res);
    if (fd < 0) die("cannot connect to next stage");
    set_nodelay(fd);
    return fd;
}

struct first_t {
    const opts_t & o;
    llama_context * c = nullptr;
    int fd = -1, n_embd = 0, nv = 0;
    llama_batch b;
    std::vector<float>   hidden;
    std::vector<pp_row>  rows;
    std::vector<float>   logits;
    std::vector<int32_t> toks;
    double busy_a = 0.0, busy_b = 0.0;
    double busy_m[3] = { 0.0, 0.0, 0.0 }; // middle stages, in chain order
    void clear_busy() { busy_a = busy_b = 0.0; busy_m[0] = busy_m[1] = busy_m[2] = 0.0; }
    int filled = 0; // --distinct: sequences 0..filled-1 hold their own prefix on both stages

    explicit first_t(const opts_t & o) : o(o) {}

    // stage A on a batch of tokens, then ship the hidden state (does not wait for the reply)
    // want: 0 argmax tokens, 1 logits rows, 2 + N speculative step with N drafts per sequence (O1)
    void send_batch(const std::vector<llama_token> & tk, const std::vector<pp_row> & meta, int want) {
        const int n = (int) tk.size();
        const double t0 = now_s();
        b.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            b.token[i] = tk[i]; b.pos[i] = meta[i].pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = meta[i].seq; b.logits[i] = 1;
        }
        if (prof_decode(c, b) != 0) die("decode (first) failed");
        hidden.resize((size_t) n * n_embd);
        for (int i = 0; i < n; ++i) memcpy(&hidden[(size_t) i * n_embd], llama_get_embeddings_ith(c, i), sizeof(float) * n_embd);
        busy_a += now_s() - t0;
        pp_req rq = { PP_MAGIC, PP_BATCH, n, n_embd, want };
        if (!send_all(fd, &rq, sizeof(rq)) || !send_all(fd, hidden.data(), sizeof(float) * hidden.size()) ||
            !send_all(fd, meta.data(), sizeof(pp_row) * meta.size())) die("send failed");
    }

    // wait for the reply of the oldest batch in flight
    int recv_reply(bool want_logits) {
        pp_rsp rs;
        if (!recv_all(fd, &rs, sizeof(rs)) || rs.magic != PP_MAGIC) die("bad response");
        bool ok;
        if (want_logits) { logits.resize((size_t) rs.n_rows * nv); ok = recv_all(fd, logits.data(), sizeof(float) * logits.size()); }
        else             { toks.resize(rs.n_rows);                 ok = recv_all(fd, toks.data(),   sizeof(int32_t) * toks.size()); }
        if (!ok) die("recv failed");
        busy_b += rs.t_compute_ms / 1000.0;
        for (int k = 0; k < 3; ++k) busy_m[k] += rs.t_mid_ms[k] / 1000.0;
        return rs.n_rows;
    }

    void reset() {
        prof_dump("first");
        llama_memory_clear(llama_get_memory(c), true);
        pp_req rq = { PP_MAGIC, PP_RESET, 0, n_embd, 0 };
        pp_rsp rs;
        if (!send_all(fd, &rq, sizeof(rq)) || !recv_all(fd, &rs, sizeof(rs))) die("reset failed");
        clear_busy();
    }

    // both stages: copy sequence 0 to sequences 1..R-1
    void seq_cp(int R) {
        for (int s = 1; s < R; ++s) llama_memory_seq_cp(llama_get_memory(c), 0, s, -1, -1);
        pp_req rq = { PP_MAGIC, PP_SEQCP, R, n_embd, 0 };
        pp_rsp rs;
        if (!send_all(fd, &rq, sizeof(rq)) || !recv_all(fd, &rs, sizeof(rs))) die("seq_cp failed");
    }

    // both stages: remove all cells of sequence s (blocking; nothing may be in flight)
    void seq_free(int s) {
        llama_memory_seq_rm(llama_get_memory(c), s, -1, -1);
        pp_req rq = { PP_MAGIC, PP_SEQFREE, s, n_embd, 0 };
        pp_rsp rs;
        if (!send_all(fd, &rq, sizeof(rq)) || !recv_all(fd, &rs, sizeof(rs))) die("seq_free failed");
    }

    // both stages: remove every sequence's cells at positions >= p0
    void seq_rm(int p0) {
        if (!llama_memory_seq_rm(llama_get_memory(c), -1, p0, -1)) die("seq_rm (first) failed");
        pp_req rq = { PP_MAGIC, PP_SEQRM, p0, n_embd, 0 };
        pp_rsp rs;
        if (!send_all(fd, &rq, sizeof(rq)) || !recv_all(fd, &rs, sizeof(rs)) || rs.n_rows != 0) die("seq_rm (last) failed");
    }
};

static void verify_pass(first_t & F, const ref_t & r) {
    F.reset();
    const int n = (int) r.prompt.size();
    int n_rows = 0, n_top1 = 0;
    double worst = 0.0;
    auto check = [&](const float * ref_row, const float * got_row) {
        double mx = 0.0;
        for (int i = 0; i < F.nv; ++i) mx = std::max(mx, std::fabs((double) ref_row[i] - (double) got_row[i]));
        worst = std::max(worst, mx);
        n_rows++;
        n_top1 += argmax(ref_row, F.nv) == argmax(got_row, F.nv);
    };
    std::vector<llama_token> tk(r.prompt.begin(), r.prompt.end());
    std::vector<pp_row> meta(n);
    for (int i = 0; i < n; ++i) meta[i] = { i, 0, 1 };
    F.send_batch(tk, meta, true);
    F.recv_reply(true);
    for (int i = 0; i < n; ++i) check(&r.L[(size_t) i * F.nv], &F.logits[(size_t) i * F.nv]);
    for (size_t i = 0; i < r.gen.size(); ++i) {
        F.send_batch({ r.gen[i] }, { { n + (int) i, 0, 1 } }, true);
        F.recv_reply(true);
        check(&r.G[i * F.nv], F.logits.data());
    }
    printf("[verify] rows %d  top1 agree %d/%d  worst max_abs %.3e  -> %s\n", n_rows, n_top1, n_rows, worst,
            (n_top1 == n_rows && worst < 1e-3) ? "PASS" : "FAIL");
    fflush(stdout);
}

// R sequences with the same prompt, M micro-batches; returns aggregate generation throughput
static void config_pass(first_t & F, const ref_t & r, int R, int M) {
    if (R % M != 0 || R > F.o.n_seq) { printf("[config %dx%d] skipped (R must be a multiple of M and <= n_seq)\n", R, M); return; }
    const int K = R / M; // sequences per micro-batch
    const int n = (int) r.prompt.size();
    const int G = F.o.n_gen;
    const int P = F.o.prefix; // shared prefix length; the prompt and generation follow it
    if (P + n + G > F.o.n_ctx_seq) { printf("[config %dx%d] skipped (prefix + prompt + gen > ctx-seq)\n", R, M); return; }
    const bool distinct = F.o.distinct && P > 0;
    if (!distinct || F.filled == 0 || R < F.filled) { F.reset(); F.filled = 0; }
    else F.seq_rm(P); // keep each sequence's own prefix, drop the previous config's prompt and generation

    double t_prefix = 0.0;
    int n_new = 0;
    if (distinct) {
        // own prefix per sequence for sequences filled..R-1, chunks of 512; the last stage handles batches in
        // the order they arrive, so two chunks are kept in flight and both boards work at the same time
        const double tq0 = now_s();
        int inflight = 0;
        for (int s = F.filled; s < R; ++s) {
            for (int p0 = 0; p0 < P; p0 += 512) {
                const int len = std::min(512, P - p0);
                std::vector<llama_token> tk(len);
                std::vector<pp_row> meta(len);
                for (int i = 0; i < len; ++i) { tk[i] = r.prompt[(p0 + i + 7 * s) % n]; meta[i] = { p0 + i, s, 0 }; }
                F.send_batch(tk, meta, false);
                if (++inflight == 2) { F.recv_reply(false); --inflight; }
            }
        }
        while (inflight-- > 0) F.recv_reply(false);
        n_new = R - F.filled;
        F.filled = R;
        t_prefix = now_s() - tq0;
    }

    // shared prefix: fill sequence 0 in chunks of 512 through both stages, then copy it to every sequence
    if (P > 0 && !distinct) {
        const double tq0 = now_s();
        for (int p0 = 0; p0 < P; p0 += 512) {
            const int len = std::min(512, P - p0);
            std::vector<llama_token> tk(len);
            std::vector<pp_row> meta(len);
            for (int i = 0; i < len; ++i) { tk[i] = r.prompt[(p0 + i) % n]; meta[i] = { p0 + i, 0, 0 }; }
            F.send_batch(tk, meta, false);
            F.recv_reply(false);
        }
        F.seq_cp(R);
        t_prefix = now_s() - tq0;
    }

    // prefill, one micro-batch at a time (not timed as generation); only the last prompt row of each sequence is output
    std::vector<std::vector<llama_token>> next(M, std::vector<llama_token>(K));
    const double tp0 = now_s();
    for (int mb = 0; mb < M; ++mb) {
        std::vector<llama_token> tk;
        std::vector<pp_row> meta;
        for (int k = 0; k < K; ++k) {
            const int seq = mb * K + k;
            for (int i = 0; i < n; ++i) { tk.push_back(r.prompt[i]); meta.push_back({ P + i, seq, i == n - 1 ? 1 : 0 }); }
        }
        F.send_batch(tk, meta, false);
        F.recv_reply(false);
        for (int k = 0; k < K; ++k) next[mb][k] = F.toks[k];
    }
    const double t_prefill = now_s() - tp0;

    // generation: keep every micro-batch in flight; the reply of micro-batch mb (round t) arrives while
    // the first stage is computing micro-batch mb+1, so the two boards work at the same time
    std::vector<llama_token> seq0;
    F.clear_busy();
    const double t0 = now_s();
    for (int t = 0; t < G; ++t) {
        for (int mb = 0; mb < M; ++mb) {
            if (t > 0) {
                // reply of this micro-batch from the previous round
                F.recv_reply(false);
                for (int k = 0; k < K; ++k) next[mb][k] = F.toks[k];
            }
            if (mb == 0) seq0.push_back(next[0][0]);
            std::vector<pp_row> meta(K);
            for (int k = 0; k < K; ++k) meta[k] = { P + n + t, mb * K + k, 1 };
            F.send_batch(next[mb], meta, false);
        }
    }
    for (int mb = 0; mb < M; ++mb) F.recv_reply(false); // drain the last round
    const double t_gen = now_s() - t0;

    int agree = 0;
    // with a prefix the context differs from the reference, so the comparison does not apply
    const int n_cmp = P > 0 ? 0 : std::min<int>((int) seq0.size(), (int) r.gen.size());
    for (int i = 0; i < n_cmp; ++i) agree += seq0[i] == r.gen[i];
    const double tps = (double) R * G / t_gen;
    std::string mids;
    for (int k = 0; k < 3; ++k) {
        if (F.busy_m[k] > 0.0) { char buf[32]; snprintf(buf, sizeof(buf), "  M%d %.0f%%", k + 1, 100.0 * F.busy_m[k] / t_gen); mids += buf; }
    }
    printf("[config %2dx%d] R %2d  M %d  per-mb %2d  gen %d tok/seq  time %.2f s  -> %.2f t/s total, %.3f t/s per seq  "
           "| busy A %.0f%%%s  B %.0f%%  | prefix %d tok %s (%d new seq) %.1f s | prefill %.1f s | seq0 vs ref %d/%d\n",
            R, M, R, M, K, G, t_gen, tps, tps / R, 100.0 * F.busy_a / t_gen, mids.c_str(), 100.0 * F.busy_b / t_gen, P,
            distinct ? "own" : "shared", distinct ? n_new : (P > 0 ? 1 : 0), t_prefix, t_prefill, agree, n_cmp);
    fflush(stdout);
}

// ------------------------------------------------------------------ serve mode (first stage): users arrive over time
//
// --serve --trace file.csv   one line per user: t_arrive_s,prompt_len,gen_len (prompt_len 0: the reference prompt,
//                            whose generated tokens are compared with the reference)
//         --policies stw,mix16,mix48,...   run the trace once per policy, in one model load:
//             stw   : while a user's prompt is not fully sent, batches hold only prompt chunks of 512 (decode
//                     pauses; the behaviour of --configs and of a server without chunked prefill)
//             mix<C>: every batch holds the ready decode users of one group plus up to C prompt tokens, rounded so
//                     that the batch is a multiple of 16 rows (6.23); with no decode user anywhere, chunks of 512
//             <policy>-srpt: any of the above, but prompt chunks go to the shortest remaining prompt first
//             dmix<C>: as mix<C>, but without fixed groups (O4): each batch takes the ready decode users that have
//                     waited longest, up to a size chosen from the 6.23 cost model (dyn_target) so that one round
//                     of all decode users is shortest; --groups is then unused, --inflight D caps the batches
//         --groups M     decode users are split into M groups (one batch each, like micro-batches; default 3)
//         --inflight D   batches in flight (default M)
//         --warm N --warm-prefix P [--warm-shared]   N users already sit with a P-token context and keep
//                        decoding for the whole run (seats 0..N-1); --warm-shared copies one prefix, otherwise
//                        every user gets its own. Between policies the warm users are cut back to P tokens
//         --duration S   stop a run after S seconds (default: when every trace user has finished)
//         --events PFX   write every event to PFX_<policy>.csv (t,kind,uid,seat,pos; uid -1 = warm user)
// Users take the lowest free seat (= sequence id) first come first served; a user that has generated gen_len
// tokens leaves and its seat is freed on every stage (PP_SEQFREE, queued behind the batches in flight).
//
// Conversations (multi-turn, E4): a trace whose lines are conv,turn,t,msg_len,gen_len. Turn 0 arrives at t (absolute);
// turn k > 0 arrives t seconds after turn k-1 of the same conversation finished (think time). A conversation keeps
// its seat and its KV between turns, so a later turn only prefills its new message (plus the last generated token,
// which was never fed). With no free seat, the conversation that has been idle longest loses its seat (PP_SEQFREE,
// event "evict"); when it comes back its whole history is prefilled again (event "adm" with p0 0, counted as a
// re-prefill). Events get the extra columns conv,turn,plen,p0.

struct arrival_t { double t; int plen; int glen; int conv = -1; int turn = 0; };

static std::vector<arrival_t> load_trace(const std::string & path) {
    std::vector<arrival_t> v;
    std::ifstream f(path);
    if (!f) die("cannot read --trace file");
    std::string line;
    int n_conv_lines = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        arrival_t a;
        if (sscanf(line.c_str(), "%d,%d,%lf,%d,%d", &a.conv, &a.turn, &a.t, &a.plen, &a.glen) == 5 && a.glen > 0 && a.plen > 0) {
            v.push_back(a); n_conv_lines++;
            continue;
        }
        a.conv = -1; a.turn = 0;
        if (sscanf(line.c_str(), "%lf,%d,%d", &a.t, &a.plen, &a.glen) == 3 && a.glen > 0) v.push_back(a);
    }
    if (n_conv_lines > 0 && n_conv_lines != (int) v.size()) die("--trace mixes conversation lines and single-user lines");
    if (n_conv_lines > 0) {
        // conversation, then turn order; the turns of a conversation must be 0, 1, 2, ...
        std::stable_sort(v.begin(), v.end(), [](const arrival_t & x, const arrival_t & y) { return x.conv != y.conv ? x.conv < y.conv : x.turn < y.turn; });
        for (size_t i = 0; i < v.size(); ++i) {
            const int want = (i > 0 && v[i - 1].conv == v[i].conv) ? v[i - 1].turn + 1 : 0;
            if (v[i].turn != want) die("--trace: the turns of a conversation must be numbered 0, 1, 2, ...");
        }
    } else {
        std::stable_sort(v.begin(), v.end(), [](const arrival_t & x, const arrival_t & y) { return x.t < y.t; });
    }
    return v;
}

// srpt (policy suffix "-srpt", e.g. dmix48-srpt): prompt chunks go to the user with the fewest prompt tokens left to
// send first (shortest remaining prompt), not in arrival order; a later conversation turn (its new message, ~65 tok)
// then does not wait behind other conversations' 1000-token first turns
struct policy_t { std::string name; bool stw = false, dyn = false, srpt = false; int chunk = 0; };

// O4 (dmix<C>): cost of one decode batch of s rows on the whole model, the 6.23 model in seconds: a 16-row gemm group
// 1.27, a 4-row group 0.39, a leftover row (one gemv each) 0.25, plus about 0.1 per batch (B=8 0.875 s, B=12 1.254 s)
static double batch_cost(int s) {
    return s <= 0 ? 0.0 : 0.10 + 1.27 * (s / 16) + 0.39 * ((s % 16) / 4) + 0.25 * (s % 4);
}

// O4: split n decode users into at most D batches so that the period of one round (every user gets one token) is
// shortest. A batch cannot be sent again before its reply is back, so the period is at least the whole cost of the
// largest batch, and every stage works through 1/n_stages of every batch: period = max(max cost, sum cost / n_stages).
// Returns { size of the largest batch, number of batches }: at most that many decode batches are in flight, each filled
// up to that size from the users that have waited longest (a straggler waits for the next batch instead of going alone).
static std::pair<int, int> dyn_target(int n, int D, int n_stages) {
    static std::map<std::pair<int, int>, std::pair<int, int>> memo;
    if (n <= 0) return { 0, 0 };
    const auto key = std::make_pair(n, D);
    const auto it = memo.find(key);
    if (it != memo.end()) return it->second;
    double best = 1e18; int best_s = n, best_g = 1;
    // parts in non-increasing order: s1 >= s2 >= ... (at most D parts)
    std::function<void(int, int, int, double, double, int)> rec = [&](int left, int maxp, int parts, double sum, double mx, int s1) {
        if (left == 0) {
            const double per = std::max(mx, sum / n_stages);
            if (per < best - 1e-9) { best = per; best_s = s1; best_g = parts; }
            return;
        }
        if (parts == D) return;
        for (int p = std::min(left, maxp); p >= 1; --p) {
            if ((long) p * (D - parts) < left) break; // the remaining parts cannot hold the rest
            const double c = batch_cost(p);
            rec(left - p, p, parts + 1, sum + c, std::max(mx, c), parts == 0 ? p : s1);
        }
    };
    rec(n, n, 0, 0.0, 0.0, 0);
    memo[key] = { best_s, best_g };
    return memo[key];
}

static std::vector<policy_t> parse_policies(const std::string & s) {
    std::vector<policy_t> v;
    std::stringstream ss(s);
    std::string it;
    while (std::getline(ss, it, ',')) {
        policy_t p;
        p.name = it;
        const std::string suf = "-srpt";
        if (it.size() > suf.size() && it.compare(it.size() - suf.size(), suf.size(), suf) == 0) {
            p.srpt = true;
            it.resize(it.size() - suf.size());
        }
        if (it == "stw") p.stw = true;
        else if (it.rfind("mix", 0) == 0 && std::atoi(it.c_str() + 3) > 0) p.chunk = std::min(512, std::atoi(it.c_str() + 3));
        else if (it.rfind("dmix", 0) == 0 && std::atoi(it.c_str() + 4) > 0) { p.dyn = true; p.chunk = std::min(512, std::atoi(it.c_str() + 4)); }
        else die("--policies: use stw, mix<C> or dmix<C>, optionally with the suffix -srpt");
        v.push_back(p);
    }
    if (v.empty()) die("--policies is empty");
    return v;
}

enum { U_QUEUED, U_PREFILL, U_WAITFIRST, U_DECODE, U_DONE };

struct user_t {
    int uid = -1;                      // trace line, -1 for warm users
    int seat = -1, group = 0, state = U_QUEUED;
    int plen = 0, glen = 0, sent = 0;  // prompt length, tokens to generate, prompt tokens sent
    int pos = 0, ngen = 0;             // position of the next decode token, tokens generated
    llama_token next = 0;              // next token to feed
    bool inflight = false, ref = false;
    double t_arr = 0.0, t_first = -1.0, t_fin = -1.0;
    std::vector<llama_token> gen;
    std::vector<double> t_tok;         // time of every generated token (the first one included)
    // conversations: this turn's prompt tokens (fed at positions p0 ..), conversation and turn, re-prefilled tokens
    int conv = -1, turn = 0, p0 = 0, msg = 0, reprefill = 0;
    std::vector<llama_token> ptok;
};

// a conversation of a conversation trace: its seat, the tokens in the KV of that seat, all its tokens so far
struct conv_t {
    int seat = -1, kv_len = 0;
    bool busy = false;                 // a turn is queued or being served
    double t_last = 0.0;               // when its last turn finished (for evicting the longest idle)
    std::vector<llama_token> toks;     // every token of the conversation (the last generated one is not in the KV)
};

struct flight_t { bool ctrl = false; std::vector<int> out; int n_dec = 0, n_pre = 0; };

static llama_token prompt_tok(const ref_t & r, const user_t & u, int p) {
    const int n = (int) r.prompt.size();
    if (!u.ptok.empty()) return u.ptok[p];
    return u.ref ? r.prompt[p] : r.prompt[(p + 7 * u.uid + 3) % n];
}

static std::string stat5(std::vector<double> v) {
    if (v.empty()) return "n 0";
    std::sort(v.begin(), v.end());
    double sum = 0.0;
    for (double x : v) sum += x;
    auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t) std::floor(f * (v.size() - 1) + 0.5))]; };
    char buf[160];
    snprintf(buf, sizeof(buf), "n %zu mean %.2f p50 %.2f p90 %.2f p99 %.2f max %.2f", v.size(), sum / v.size(), q(0.5), q(0.9), q(0.99), v.back());
    return buf;
}

// N warm users with a P-token prefix each (or one copied prefix), two chunks in flight
static void serve_warm(first_t & F, const ref_t & r) {
    const int N = F.o.warm, P = F.o.warm_prefix, n = (int) r.prompt.size();
    const double t0 = now_s();
    int inflight = 0;
    for (int s = 0; s < (F.o.warm_shared ? 1 : N); ++s) {
        for (int p0 = 0; p0 < P; p0 += 512) {
            const int len = std::min(512, P - p0);
            std::vector<llama_token> tk(len);
            std::vector<pp_row> meta(len);
            for (int i = 0; i < len; ++i) { tk[i] = r.prompt[(p0 + i + 7 * s) % n]; meta[i] = { p0 + i, s, 0 }; }
            F.send_batch(tk, meta, false);
            if (++inflight == 2) { F.recv_reply(false); --inflight; }
        }
    }
    while (inflight-- > 0) F.recv_reply(false);
    if (F.o.warm_shared) F.seq_cp(N);
    printf("[serve] warm-up: %d users x %d tok (%s) %.1f s, rss %ld MiB\n", N, P, F.o.warm_shared ? "shared" : "own", now_s() - t0, rss_mib());
    fflush(stdout);
}

static void serve_run(first_t & F, const ref_t & r, const std::vector<arrival_t> & arr, const policy_t & pol) {
    const opts_t & o = F.o;
    const int N = o.warm, M = o.groups, D = o.inflight > 0 ? o.inflight : o.groups;
    const int n_ref = (int) r.prompt.size(), n_arr = (int) arr.size();

    // conversation trace: turn 0 is due at its t, a later turn when the previous one has finished (+ think time)
    const bool conv_mode = n_arr > 0 && arr[0].conv >= 0;
    if (conv_mode && N > 0) die("--warm cannot be combined with a conversation trace");
    std::vector<conv_t> convs;
    std::vector<double> t_due(n_arr, 1e18);
    std::vector<char> arrived(n_arr, 0);
    for (int i = 0; i < n_arr; ++i) {
        if (!conv_mode || arr[i].turn == 0) t_due[i] = arr[i].t;
        if (conv_mode && arr[i].conv >= (int) convs.size()) convs.resize(arr[i].conv + 1);
    }
    int n_evict = 0;

    std::vector<user_t> us;
    std::vector<int> seat_user(o.n_seq, -1); // >= 0: seat taken (by a user, or by a conversation in conv_mode)
    for (int s = 0; s < N; ++s) {
        user_t u;
        u.seat = s; u.group = s % M; u.state = U_DECODE; u.pos = o.warm_prefix; u.next = r.prompt[s % n_ref];
        us.push_back(u);
        seat_user[s] = s;
    }

    FILE * ev = nullptr;
    if (!o.events.empty()) {
        const std::string path = o.events + "_" + pol.name + ".csv";
        ev = fopen(path.c_str(), "w");
        if (!ev) die("cannot write --events file");
        fprintf(ev, "t,kind,uid,seat,pos,conv,turn,plen,p0\n");
    }
    auto event = [&](double t, const char * k, const user_t & u, int pos) {
        if (ev) fprintf(ev, "%.4f,%s,%d,%d,%d,%d,%d,%d,%d\n", t, k, u.uid, u.seat, pos, u.conv, u.turn, u.plen, u.p0);
    };

    std::deque<flight_t> fl;
    int n_bat = 0, next_group = 0, n_done = 0;
    long n_tok_gen = 0, n_tok_pre = 0;
    bool stop = false;
    double t_print = 60.0, t_last = 0.0;
    std::vector<llama_token> tk;
    std::vector<pp_row> meta;

    // free a seat on every stage without waiting: the PP_SEQFREE is queued behind the batches in flight
    auto free_seat = [&](int seat) {
        llama_memory_seq_rm(llama_get_memory(F.c), seat, -1, -1);
        pp_req rq = { PP_MAGIC, PP_SEQFREE, seat, F.n_embd, 0 };
        if (!send_all(F.fd, &rq, sizeof(rq))) die("send failed");
        flight_t f;
        f.ctrl = true;
        fl.push_back(f);
        seat_user[seat] = -1;
    };

    // a trace user that has generated gen_len tokens leaves and frees its seat; a conversation turn keeps the seat
    // and the KV, and the conversation's next turn becomes due after its think time
    auto finish = [&](int ui, double t) {
        user_t & u = us[ui];
        u.state = U_DONE; u.t_fin = t;
        event(t, "fin", u, u.pos);
        if (u.uid < 0) return;
        n_done++;
        if (!conv_mode) { free_seat(u.seat); return; }
        conv_t & cv = convs[u.conv];
        cv.toks.insert(cv.toks.end(), u.gen.begin(), u.gen.end());
        cv.kv_len = u.p0 + u.plen + u.ngen - 1; // the last generated token is not fed
        if ((int) cv.toks.size() != cv.kv_len + 1) die("conversation token count does not match its KV");
        cv.busy = false; cv.t_last = t;
        const int nx = u.uid + 1;
        if (nx < n_arr && arr[nx].conv == u.conv) t_due[nx] = t + arr[nx].t;
    };

    printf("[serve %s] start: %d warm users, %d trace users, groups %d, in flight %d\n", pol.name.c_str(), N, n_arr, M, D);
    fflush(stdout);
    F.clear_busy();
    const double t0 = now_s();

    while (true) {
        const double t = now_s() - t0;

        // arrivals (time stamped with the due time, not when they are noticed)
        for (int i = 0; i < n_arr; ++i) {
            if (arrived[i] || t_due[i] > t) continue;
            arrived[i] = 1;
            user_t u;
            u.uid = i; u.plen = arr[i].plen; u.glen = arr[i].glen; u.t_arr = t_due[i];
            if (conv_mode) {
                u.conv = arr[i].conv; u.turn = arr[i].turn; u.msg = arr[i].plen;
                conv_t & cv = convs[u.conv];
                if ((int) cv.toks.size() + u.msg + u.glen > o.n_ctx_seq) die("conversation longer than --ctx-seq");
                cv.busy = true;
            } else {
                if (u.plen <= 0) { u.ref = true; u.plen = n_ref; }
                if (u.plen + u.glen > o.n_ctx_seq) die("trace user longer than --ctx-seq");
            }
            us.push_back(u);
            event(u.t_arr, "arr", us.back(), 0);
        }
        // admission: first come first served; lowest free seat; join the group with the fewest active users.
        // A conversation reuses its own seat; with no free seat it takes the seat of the longest idle conversation.
        for (size_t i = 0; i < us.size(); ++i) {
            if (us[i].state != U_QUEUED) continue;
            int seat = -1;
            if (conv_mode && convs[us[i].conv].seat >= 0) seat = convs[us[i].conv].seat;
            for (int s = 0; s < o.n_seq && seat < 0; ++s) if (seat_user[s] < 0) seat = s;
            if (seat < 0 && conv_mode) {
                int victim = -1;
                for (int c = 0; c < (int) convs.size(); ++c) {
                    const conv_t & cv = convs[c];
                    if (cv.seat < 0 || cv.busy) continue;
                    if (victim < 0 || cv.t_last < convs[victim].t_last) victim = c;
                }
                if (victim >= 0) {
                    conv_t & vc = convs[victim];
                    seat = vc.seat;
                    user_t tmp; tmp.uid = -1; tmp.conv = victim; tmp.seat = seat;
                    event(t, "evict", tmp, vc.kv_len);
                    free_seat(seat);
                    vc.seat = -1; vc.kv_len = 0;
                    n_evict++;
                }
            }
            if (seat < 0) { if (conv_mode) continue; break; }
            std::vector<int> cnt(M, 0);
            for (const user_t & v : us) if (v.state != U_QUEUED && v.state != U_DONE) cnt[v.group]++;
            user_t & u = us[i];
            u.seat = seat; u.group = (int) (std::min_element(cnt.begin(), cnt.end()) - cnt.begin()); u.state = U_PREFILL;
            if (conv_mode) {
                conv_t & cv = convs[u.conv];
                if (cv.seat == seat) {
                    // the KV holds all but the last generated token: feed it, then the new message
                    u.p0 = cv.kv_len;
                    u.ptok.assign(cv.toks.begin() + cv.kv_len, cv.toks.end());
                } else {
                    // no KV for this conversation: prefill its whole history (a re-prefill unless it is the first turn)
                    u.p0 = 0;
                    u.ptok = cv.toks;
                    u.reprefill = (int) cv.toks.size();
                    cv.seat = seat; cv.kv_len = 0;
                }
                for (int j = 0; j < u.msg; ++j) {
                    const llama_token tkn = r.prompt[(j + 131 * u.conv + 17 * u.turn + 3) % n_ref];
                    u.ptok.push_back(tkn);
                    cv.toks.push_back(tkn);
                }
                u.plen = (int) u.ptok.size();
                seat_user[seat] = u.conv;
            } else {
                seat_user[seat] = (int) i;
            }
            event(t, "adm", u, u.p0);
        }

        if (!stop && ((n_arr > 0 && n_done == n_arr) || (o.duration > 0.0 && t > o.duration))) stop = true;

        // fill the pipeline
        while (!stop && n_bat < D) {
            tk.clear(); meta.clear();
            flight_t f;
            bool any_pre = false, any_dec = false;
            for (const user_t & u : us) { any_pre |= u.state == U_PREFILL; any_dec |= u.state == U_DECODE; }
            int budget = 0; // prompt tokens in this batch
            if (pol.stw && any_pre) {
                budget = 512;
            } else if (pol.dyn) {
                // O4: no fixed groups; take up to dyn_target ready users, those that have waited longest first
                int n_act = 0;
                std::vector<std::pair<double, int>> ready;
                for (size_t i = 0; i < us.size(); ++i) {
                    const user_t & u = us[i];
                    if (u.state != U_DECODE) continue;
                    n_act++;
                    if (!u.inflight) ready.push_back({ u.t_tok.empty() ? -1.0 : u.t_tok.back(), (int) i });
                }
                std::sort(ready.begin(), ready.end());
                const std::pair<int, int> tg = dyn_target(n_act, D, 2);
                const int target = std::min(512, tg.first);
                int n_dec_bat = 0;
                for (const flight_t & q : fl) if (!q.ctrl && q.n_dec > 0) n_dec_bat++;
                if (n_dec_bat >= tg.second) ready.clear(); // enough decode batches in flight: the ready users wait
                for (const auto & rd : ready) {
                    if (f.n_dec >= target) break;
                    user_t & u = us[rd.second];
                    tk.push_back(u.next);
                    meta.push_back({ u.pos, u.seat, 1 });
                    f.out.push_back(rd.second);
                    u.inflight = true;
                    f.n_dec++;
                }
                if (any_pre) {
                    budget = any_dec ? pol.chunk : 512;
                    if (f.n_dec > 0) budget = (f.n_dec + budget + 15) / 16 * 16 - f.n_dec;
                    budget = std::min(budget, 512 - f.n_dec);
                }
            } else {
                for (int k = 0; k < M && f.n_dec == 0; ++k) {
                    const int g = (next_group + k) % M;
                    for (size_t i = 0; i < us.size() && f.n_dec < 512; ++i) {
                        user_t & u = us[i];
                        if (u.state != U_DECODE || u.inflight || u.group != g) continue;
                        tk.push_back(u.next);
                        meta.push_back({ u.pos, u.seat, 1 });
                        f.out.push_back((int) i);
                        u.inflight = true;
                        f.n_dec++;
                    }
                    if (f.n_dec > 0) next_group = (g + 1) % M;
                }
                if (any_pre && !pol.stw) {
                    budget = any_dec ? pol.chunk : 512;
                    if (f.n_dec > 0) budget = (f.n_dec + budget + 15) / 16 * 16 - f.n_dec;
                    budget = std::min(budget, 512 - f.n_dec);
                }
            }
            std::vector<int> pord; // users with prompt tokens left: arrival order, or shortest remaining first (srpt)
            for (size_t i = 0; i < us.size(); ++i) if (us[i].state == U_PREFILL) pord.push_back((int) i);
            if (pol.srpt) {
                std::stable_sort(pord.begin(), pord.end(), [&](int a, int b) {
                    return us[a].plen - us[a].sent < us[b].plen - us[b].sent;
                });
            }
            for (int i : pord) {
                if (budget <= 0) break;
                user_t & u = us[i];
                const int k = std::min(budget, u.plen - u.sent);
                for (int j = 0; j < k; ++j) {
                    const int p = u.sent + j;
                    const bool last = p == u.plen - 1;
                    tk.push_back(prompt_tok(r, u, p));
                    meta.push_back({ u.p0 + p, u.seat, last ? 1 : 0 });
                    if (last) f.out.push_back((int) i);
                }
                u.sent += k; budget -= k; f.n_pre += k;
                if (u.sent == u.plen) u.state = U_WAITFIRST;
            }
            if (tk.empty()) break;
            F.send_batch(tk, meta, false);
            n_tok_pre += f.n_pre;
            fl.push_back(f);
            n_bat++;
        }

        if (fl.empty()) {
            if (stop) break;
            double t_next = 1e18;
            for (int i = 0; i < n_arr; ++i) if (!arrived[i]) t_next = std::min(t_next, t_due[i]);
            if (t_next < 1e17) {
                const double dt = t_next - (now_s() - t0);
                if (dt > 0) usleep((useconds_t) (std::min(dt, 1.0) * 1e6));
                continue;
            }
            if (o.duration > 0.0) { usleep(100000); continue; }
            break; // nothing left to do
        }

        // oldest reply
        flight_t f = std::move(fl.front());
        fl.pop_front();
        F.recv_reply(false);
        const double tr = now_s() - t0;
        t_last = tr;
        if (f.ctrl) continue;
        n_bat--;
        if (F.toks.size() != f.out.size()) die("reply rows do not match the batch");
        for (size_t j = 0; j < f.out.size(); ++j) {
            const int ui = f.out[j];
            user_t & u = us[ui];
            const llama_token tok = F.toks[j];
            u.gen.push_back(tok); u.t_tok.push_back(tr); u.next = tok; u.ngen++;
            n_tok_gen++;
            if (u.state == U_WAITFIRST) {
                u.state = U_DECODE; u.pos = u.p0 + u.plen; u.t_first = tr;
                event(tr, "first", u, u.pos);
            } else {
                u.inflight = false; u.pos++;
                event(tr, "tok", u, u.pos);
            }
            if (u.uid >= 0 && u.ngen >= u.glen) finish(ui, tr);
            else if (u.uid < 0 && u.pos + 1 >= o.n_ctx_seq) finish(ui, tr); // warm user out of context: stops decoding
        }

        if (tr > t_print) {
            t_print += 60.0;
            int c[5] = { 0, 0, 0, 0, 0 };
            for (const user_t & u : us) c[u.state]++;
            printf("[serve %s] t %.0f s  queued %d  prefill %d  decode %d  done %d/%d  gen %ld tok  prompt %ld tok  rss %ld MiB\n",
                   pol.name.c_str(), tr, c[U_QUEUED], c[U_PREFILL] + c[U_WAITFIRST], c[U_DECODE], n_done, n_arr, n_tok_gen, n_tok_pre, rss_mib());
            fflush(stdout);
            if (ev) fflush(ev); // keep the events on disk if the run is cut off
        }
    }

    // users still holding a seat (time limit), and conversations: free them now that nothing is in flight
    if (conv_mode) {
        for (conv_t & cv : convs) if (cv.seat >= 0) { F.seq_free(cv.seat); cv.seat = -1; }
    } else {
        for (const user_t & u : us) {
            if (u.uid >= 0 && u.seat >= 0 && u.state != U_DONE && u.state != U_QUEUED) F.seq_free(u.seat);
        }
    }
    if (ev) fclose(ev);

    // summary
    const double T = t_last;
    double w0 = -1.0, w1 = -1.0; // window: first arrival .. last first token of the trace users
    for (const user_t & u : us) {
        if (u.uid < 0) continue;
        if (w0 < 0.0 || u.t_arr < w0) w0 = u.t_arr;
        w1 = std::max(w1, u.t_first >= 0.0 ? u.t_first : T);
    }
    std::vector<double> iv_pre, iv_win, iv_post, ttft, tbt;
    long warm_win_tok = 0;
    for (const user_t & u : us) {
        if (u.uid < 0) {
            for (size_t k = 0; k < u.t_tok.size(); ++k) {
                const double te = u.t_tok[k];
                if (w0 >= 0.0 && te >= w0 && te <= w1) warm_win_tok++;
                if (k == 0) continue;
                const double d = te - u.t_tok[k - 1];
                if (w0 < 0.0 || te < w0) iv_pre.push_back(d); else if (te <= w1) iv_win.push_back(d); else iv_post.push_back(d);
            }
        } else {
            if (u.t_first >= 0.0) ttft.push_back(u.t_first - u.t_arr);
            for (size_t k = 1; k < u.t_tok.size(); ++k) tbt.push_back(u.t_tok[k] - u.t_tok[k - 1]);
        }
    }
    std::string mids;
    for (int k = 0; k < 3; ++k) {
        if (F.busy_m[k] > 0.0) { char buf[32]; snprintf(buf, sizeof(buf), "  M%d %.0f%%", k + 1, 100.0 * F.busy_m[k] / T); mids += buf; }
    }
    printf("[serve %s] run %.1f s | generated %ld tok, %.2f t/s | prompt %ld tok | users done %d/%d | busy A %.0f%%%s  B %.0f%%\n",
           pol.name.c_str(), T, n_tok_gen, n_tok_gen / std::max(T, 1e-9), n_tok_pre, n_done, n_arr,
           100.0 * F.busy_a / T, mids.c_str(), 100.0 * F.busy_b / T);
    if (N > 0) {
        printf("[serve %s] warm interval s, before window: %s\n", pol.name.c_str(), stat5(iv_pre).c_str());
        printf("[serve %s] warm interval s, window %.1f-%.1f s: %s | %.1f tok per warm user, %.2f t/s warm total\n",
               pol.name.c_str(), w0, w1, stat5(iv_win).c_str(), (double) warm_win_tok / N, w1 > w0 ? warm_win_tok / (w1 - w0) : 0.0);
        printf("[serve %s] warm interval s, after window:  %s\n", pol.name.c_str(), stat5(iv_post).c_str());
    }
    printf("[serve %s] first-token wait s: %s\n", pol.name.c_str(), stat5(ttft).c_str());
    printf("[serve %s] new users' token interval s: %s\n", pol.name.c_str(), stat5(tbt).c_str());
    if (conv_mode) {
        // first turns (whole first message), later turns that kept their KV, later turns that were re-prefilled
        std::vector<double> w0t, wkeep, wre, dur_later;
        long re_tok = 0;
        for (const user_t & u : us) {
            if (u.uid < 0 || u.t_first < 0.0) continue;
            const double w = u.t_first - u.t_arr;
            if (u.turn == 0) w0t.push_back(w);
            else if (u.reprefill > 0) { wre.push_back(w); re_tok += u.reprefill; }
            else wkeep.push_back(w);
            if (u.turn > 0 && u.t_fin >= 0.0) dur_later.push_back(u.t_fin - u.t_arr);
        }
        printf("[serve %s] conv: %zu conversations, %d turns, %d evictions, %zu re-prefills (%ld tok)\n",
               pol.name.c_str(), convs.size(), n_arr, n_evict, wre.size(), re_tok);
        printf("[serve %s] conv first-token wait s, turn 0:              %s\n", pol.name.c_str(), stat5(w0t).c_str());
        printf("[serve %s] conv first-token wait s, later turns, KV kept: %s\n", pol.name.c_str(), stat5(wkeep).c_str());
        printf("[serve %s] conv first-token wait s, later turns, re-prefill: %s\n", pol.name.c_str(), stat5(wre).c_str());
        printf("[serve %s] conv turn time s (arrival to last token), later turns: %s\n", pol.name.c_str(), stat5(dur_later).c_str());
        // every conversation's tokens (prompts + replies), to compare runs with and without evictions
        for (size_t c = 0; c < convs.size(); ++c) {
            uint64_t h = 1469598103934665603ULL;
            for (llama_token tkn : convs[c].toks) { h ^= (uint32_t) tkn; h *= 1099511628211ULL; }
            printf("[serve %s conv %zu] tokens %zu hash %016llx\n", pol.name.c_str(), c, convs[c].toks.size(), (unsigned long long) h);
        }
        fflush(stdout);
        return; // one line per turn would be hundreds of lines: they are in the events file
    }
    for (const user_t & u : us) {
        if (u.uid < 0) continue;
        std::string refs;
        if (u.ref) {
            const int n_cmp = std::min<int>((int) u.gen.size(), (int) r.gen.size());
            int agree = 0;
            for (int i = 0; i < n_cmp; ++i) agree += u.gen[i] == r.gen[i];
            char buf[48]; snprintf(buf, sizeof(buf), "  ref agree %d/%d", agree, n_cmp); refs = buf;
        }
        const double mean_tbt = u.t_tok.size() > 1 ? (u.t_tok.back() - u.t_tok.front()) / (u.t_tok.size() - 1) : 0.0;
        printf("[serve %s user %d] arrive %.1f  prompt %d  wait %.1f s  gen %d/%d  done %.1f  mean interval %.2f s%s\n",
               pol.name.c_str(), u.uid, u.t_arr, u.plen, u.t_first >= 0.0 ? u.t_first - u.t_arr : -1.0, u.ngen, u.glen,
               u.t_fin, mean_tbt, refs.c_str());
    }
    fflush(stdout);
}

static void serve_main(first_t & F, const ref_t & r) {
    const opts_t & o = F.o;
    std::vector<arrival_t> arr;
    if (!o.trace.empty()) arr = load_trace(o.trace);
    if (arr.empty() && o.duration <= 0.0) die("--serve needs a --trace with users or a --duration");
    if (o.groups < 1) die("--groups must be >= 1");
    if (o.warm > o.n_seq) die("--warm is larger than --n-seq");
    if (o.warm > 0 && o.warm_prefix + 16 > o.n_ctx_seq) die("--warm-prefix leaves no room in --ctx-seq");
    const std::vector<policy_t> pols = parse_policies(o.policies);
    printf("[serve] trace %s: %zu users; warm %d x %d tok (%s); groups %d; policies %s\n", o.trace.c_str(), arr.size(),
           o.warm, o.warm_prefix, o.warm_shared ? "shared" : "own", o.groups, o.policies.c_str());
    fflush(stdout);
    F.reset();
    F.filled = 0;
    if (o.warm > 0) serve_warm(F, r);
    for (size_t i = 0; i < pols.size(); ++i) {
        if (i > 0) { if (o.warm > 0) F.seq_rm(o.warm_prefix); else F.reset(); }
        serve_run(F, r, arr, pols[i]);
    }
}

// ------------------------------------------------------------------ middle stage (server and client)

// payload size of a reply: argmax tokens or logits rows of the output rows; control replies have none
static size_t rsp_payload_bytes(const pp_rsp & rs) {
    if (rs.n_rows <= 0) return 0;
    return (size_t) rs.n_rows * (rs.n_vocab > 0 ? sizeof(float) * (size_t) rs.n_vocab : sizeof(int32_t));
}

static int run_mid(const opts_t & o) {
    if (o.split <= 0 || o.end <= o.split) die("mid stage needs -s A -e B with 0 < A < B");
    if (o.next.empty()) die("mid stage needs --next");
    if (o.stage_id < 1 || o.stage_id > 3) die("--stage-id must be 1..3");
    llama_model * m = load_stage(o, o.split, o.end, "mid");
    llama_context * c = make_ctx(o, m, true, o.split);
    const int n_embd = llama_model_n_embd(m);
    const int n_max  = std::min(o.n_seq * o.n_ctx_seq, 8192);

    std::string host, port;
    split_hostport(o.listen, host, port);
    const int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t) std::atoi(port.c_str()));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) die("bad listen address");
    if (bind(ls, (sockaddr *) &addr, sizeof(addr)) != 0) die("bind failed");
    if (listen(ls, 1) != 0) die("listen failed");
    printf("[mid] layers [%d, %d), stage-id %d, listening on %s, next %s\n", o.split, o.end, o.stage_id, o.listen.c_str(), o.next.c_str());
    fflush(stdout);

    llama_batch b = llama_batch_init(n_max, n_embd, 1);
    std::vector<float>  embd, hidden;
    std::vector<pp_row> rows;

    bool running = true;
    while (running) {
        const int pfd = accept(ls, nullptr, nullptr);
        if (pfd < 0) continue;
        set_nodelay(pfd);
        const int nfd = connect_to(o.next);
        printf("[mid] client connected, next connected\n");
        fflush(stdout);

        // compute time of each forwarded request that expects a reply, in order (replies come back in order)
        std::mutex mu;
        std::deque<float> t_queue;
        double busy = 0.0;
        const double t_session = now_s();

        // replies: next -> previous, adding this stage's compute time
        std::thread up([&]() {
            pp_rsp rs;
            std::vector<char> payload;
            while (recv_all(nfd, &rs, sizeof(rs))) {
                payload.resize(rsp_payload_bytes(rs));
                if (!payload.empty() && !recv_all(nfd, payload.data(), payload.size())) break;
                float t = 0.0f;
                { std::lock_guard<std::mutex> lk(mu); if (!t_queue.empty()) { t = t_queue.front(); t_queue.pop_front(); } }
                rs.t_mid_ms[o.stage_id - 1] += t;
                if (!send_all(pfd, &rs, sizeof(rs))) break;
                if (!payload.empty() && !send_all(pfd, payload.data(), payload.size())) break;
            }
        });
        auto push_t = [&](float t) { std::lock_guard<std::mutex> lk(mu); t_queue.push_back(t); };

        // requests: previous -> this stage -> next
        pp_req rq;
        while (recv_all(pfd, &rq, sizeof(rq))) {
            if (rq.magic != PP_MAGIC) { fprintf(stderr, "bad magic\n"); break; }
            if (rq.type == PP_RESET || rq.type == PP_SEQCP || rq.type == PP_SEQRM || rq.type == PP_SEQFREE) {
                llama_memory_t mem = llama_get_memory(c);
                if (rq.type == PP_RESET) { prof_dump("mid"); llama_memory_clear(mem, true); }
                if (rq.type == PP_SEQCP) for (int sq = 1; sq < rq.n_tokens; ++sq) llama_memory_seq_cp(mem, 0, sq, -1, -1);
                if (rq.type == PP_SEQRM && !llama_memory_seq_rm(mem, -1, rq.n_tokens, -1)) die("seq_rm (mid) failed");
                if (rq.type == PP_SEQFREE) llama_memory_seq_rm(mem, rq.n_tokens, -1, -1);
                push_t(0.0f);
                if (!send_all(nfd, &rq, sizeof(rq))) break;
                continue;
            }
            if (rq.type == PP_QUIT || rq.type == PP_SHUTDOWN) {
                send_all(nfd, &rq, sizeof(rq));
                if (rq.type == PP_SHUTDOWN) running = false;
                break;
            }
            if (rq.type != PP_BATCH || rq.n_embd != n_embd || rq.n_tokens <= 0 || rq.n_tokens > n_max) {
                fprintf(stderr, "bad request\n");
                break;
            }
            const int n = rq.n_tokens;
            embd.resize((size_t) n * n_embd);
            rows.resize(n);
            if (!recv_all(pfd, embd.data(), embd.size() * sizeof(float))) break;
            if (!recv_all(pfd, rows.data(), rows.size() * sizeof(pp_row))) break;

            const double t0 = now_s();
            b.n_tokens = n;
            memcpy(b.embd, embd.data(), embd.size() * sizeof(float));
            for (int i = 0; i < n; ++i) {
                b.pos[i] = rows[i].pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = rows[i].seq; b.logits[i] = 1;
            }
            if (prof_decode(c, b) != 0) { fprintf(stderr, "decode failed\n"); break; }
            hidden.resize((size_t) n * n_embd);
            for (int i = 0; i < n; ++i) memcpy(&hidden[(size_t) i * n_embd], llama_get_embeddings_ith(c, i), sizeof(float) * n_embd);
            const double dt = now_s() - t0;
            busy += dt;
            push_t((float) (dt * 1000.0));
            if (!send_all(nfd, &rq, sizeof(rq)) || !send_all(nfd, hidden.data(), hidden.size() * sizeof(float)) ||
                !send_all(nfd, rows.data(), rows.size() * sizeof(pp_row))) break;
        }
        shutdown(nfd, SHUT_WR);  // the next stage closes after QUIT; the reply thread then ends
        up.join();
        close(nfd);
        close(pfd);
        printf("[mid] client disconnected (compute %.1f s of %.1f s)\n", busy, now_s() - t_session);
        fflush(stdout);
    }
    close(ls);
    llama_batch_free(b);
    llama_free(c);
    llama_model_free(m);
    return 0;
}


// ------------------------------------------------------------------ O1: speculative decoding through the pipeline

static uint64_t fnv1a(const std::vector<llama_token> & v) {
    uint64_t h = 1469598103934665603ULL;
    for (llama_token t : v) { h ^= (uint32_t) t; h *= 1099511628211ULL; }
    return h;
}

// prompts of --prompts, one per line, in the Gemma 4 chat template (one user turn, thinking off)
static std::vector<std::vector<llama_token>> load_prompts(const llama_vocab * vocab, const std::string & path) {
    std::ifstream f(path);
    if (!f) die("cannot read --prompts");
    std::vector<std::vector<llama_token>> res;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const std::string text = "<|turn>user\n" + line + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
        std::vector<llama_token> tk(text.size() + 16);
        const int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tk.data(), (int32_t) tk.size(), true, true);
        if (n <= 0) die("tokenize failed");
        tk.resize(n);
        res.push_back(tk);
    }
    if (res.empty()) die("--prompts is empty");
    return res;
}

static std::string detok(const llama_vocab * vocab, const std::vector<llama_token> & v) {
    std::string s;
    char buf[256];
    for (llama_token t : v) {
        const int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
        if (n > 0) s.append(buf, n);
    }
    std::string e;
    for (char ch : s) { if (ch == '\n') e += "\\n"; else e += ch; }
    return e;
}

// every prompt once, in waves of R sequences split into M micro-batches (kept in flight like --configs);
// N = --draft drafts per step (0: plain decoding through the same loop)
static void spec_pass(first_t & F, const llama_vocab * vocab, const std::vector<std::vector<llama_token>> & prompts, int R, int M, int N) {
    const opts_t & o = F.o;
    const int G = o.n_gen, stride = 2 * N + 2;
    if (R % M != 0 || R > o.n_seq) { printf("[spec %dx%d] skipped (R must be a multiple of M and <= n_seq)\n", R, M); return; }
    const int K = R / M;
    struct sq_t { int prompt = 0; llama_pos pos = 0; llama_token last = 0; std::vector<llama_token> dr, out; bool done = false; int steps = 0, acc = 0; };
    long n_gen = 0, n_steps = 0, n_drafted = 0, n_acc = 0;
    double t_gen = 0.0, t_prefill = 0.0, busy_a = 0.0, busy_b = 0.0;
    std::vector<sq_t> all;
    const int P = (int) prompts.size();

    // apply the reply of sequence i: accepted tokens, rejected rows out of the first stage's KV, new drafts
    auto apply = [&](sq_t & q, int seq, const int32_t * r, bool count) {
        const int n_take = r[0];
        const int a = n_take - 1; // accepted drafts
        if (count) { q.steps++; q.acc += a; n_steps++; n_drafted += (int) q.dr.size(); n_acc += a; }
        // the batch put last, dr[0..] at pos..pos+k; keep last + the accepted drafts
        if (a < (int) q.dr.size() && !llama_memory_seq_rm(llama_get_memory(F.c), seq, q.pos + a + 1, -1)) die("spec seq_rm (first) failed");
        q.pos += a + 1;
        q.last = r[a + 1];
        for (int j = 0; j < n_take && !q.done; ++j) {
            q.out.push_back(r[1 + j]);
            if ((int) q.out.size() >= G || llama_vocab_is_eog(vocab, r[1 + j])) q.done = true;
        }
        q.dr.assign(r + N + 2, r + stride);
    };

    for (int w0 = 0; w0 < P; w0 += R) {
        const int nw = std::min(R, P - w0);
        F.reset();
        std::vector<sq_t> sq(nw);
        // prefill every prompt of the wave in one batch; only the last row of a prompt is output (no drafts to verify)
        std::vector<llama_token> tk;
        std::vector<pp_row> meta;
        for (int i = 0; i < nw; ++i) {
            sq[i].prompt = w0 + i;
            const auto & pr = prompts[w0 + i];
            if ((int) pr.size() + G + N + 1 > o.n_ctx_seq) die("prompt + gen + drafts longer than --ctx-seq");
            for (int j = 0; j < (int) pr.size(); ++j) { tk.push_back(pr[j]); meta.push_back({ j, i, j + 1 == (int) pr.size() ? 1 : 0 }); }
            sq[i].pos = (llama_pos) pr.size() - 1; // the reply's apply() advances past the last prompt row
        }
        const double tp0 = now_s();
        F.send_batch(tk, meta, 2 + N);
        if (F.recv_reply(false) != nw * stride) die("bad spec prefill reply");
        for (int i = 0; i < nw; ++i) apply(sq[i], i, &F.toks[(size_t) i * stride], false);
        t_prefill += now_s() - tp0;

        // generation: micro-batch mb holds sequences [mb*K, mb*K+K) of the wave; one batch per micro-batch in flight
        F.clear_busy();
        const double t0 = now_s();
        std::deque<std::pair<int, std::vector<int>>> inflight; // micro-batch, its sequences in row order
        auto send_mb = [&](int mb) {
            std::vector<int> ss;
            std::vector<llama_token> btk;
            std::vector<pp_row> bm;
            for (int k = 0; k < K; ++k) {
                const int i = mb * K + k;
                if (i >= nw || sq[i].done) continue;
                ss.push_back(i);
                btk.push_back(sq[i].last); bm.push_back({ sq[i].pos, i, 1 });
                for (int j = 0; j < (int) sq[i].dr.size(); ++j) { btk.push_back(sq[i].dr[j]); bm.push_back({ sq[i].pos + 1 + j, i, 1 }); }
            }
            if (ss.empty()) return;
            F.send_batch(btk, bm, 2 + N);
            inflight.emplace_back(mb, ss);
        };
        for (int mb = 0; mb < M; ++mb) send_mb(mb);
        while (!inflight.empty()) {
            auto [mb, ss] = inflight.front();
            inflight.pop_front();
            if (F.recv_reply(false) != (int) ss.size() * stride) die("bad spec reply");
            for (size_t j = 0; j < ss.size(); ++j) apply(sq[ss[j]], ss[j], &F.toks[j * stride], true);
            send_mb(mb);
        }
        t_gen += now_s() - t0;
        busy_a += F.busy_a; busy_b += F.busy_b;
        for (auto & q : sq) { n_gen += (long) q.out.size(); all.push_back(q); }
    }
    const double wall = t_prefill + t_gen;
    printf("[spec %2dx%d] draft %d  prompts %d  gen %ld tok  gen time %.2f s -> %.3f t/s  (with prefill %.1f s: %.3f t/s)  "
           "steps %ld  tok/step/seq %.2f  accepted %ld/%ld (%.3f)  | busy A %.0f%%  B %.0f%%\n",
           R, M, N, P, n_gen, t_gen, n_gen / t_gen, t_prefill, n_gen / wall, n_steps,
           n_steps ? (double) (n_gen - P) / n_steps : 0.0, n_acc, n_drafted, n_drafted ? (double) n_acc / n_drafted : 0.0,
           100.0 * busy_a / t_gen, 100.0 * busy_b / t_gen);
    for (const auto & q : all) {
        printf("[spec %2dx%d draft %d prompt %d] tokens %zu steps %d acc %d hash %016llx | %s\n", R, M, N, q.prompt, q.out.size(),
               q.steps, q.acc, (unsigned long long) fnv1a(q.out), detok(vocab, q.out).c_str());
    }
    fflush(stdout);
}

static int run_first(const opts_t & o) {
    const ref_t r = load_ref(o.ref);
    const int S = o.split > 0 ? o.split : r.n_layer / 2;
    llama_model * m = load_stage(o, 0, S, "first");
    first_t F(o);
    F.c      = make_ctx(o, m, true, 0);
    F.n_embd = llama_model_n_embd(m);
    F.nv     = r.n_vocab;
    if (F.n_embd != r.n_embd) die("n_embd mismatch with ref");
    F.b = llama_batch_init(std::min(o.n_seq * o.n_ctx_seq, 8192), 0, 1);

    printf("[first] connecting to %s ...\n", o.next.c_str());
    fflush(stdout);
    F.fd = connect_to(o.next);
    printf("[first] connected\n");
    fflush(stdout);

    if (o.verify) verify_pass(F, r);

    if (o.serve) serve_main(F, r);
    if (!o.spec.empty()) {
        const llama_vocab * vocab = llama_model_get_vocab(m);
        const auto prompts = load_prompts(vocab, o.prompts);
        printf("[spec] %zu prompts (%zu..%zu tokens), draft %d, gen %d\n", prompts.size(),
               std::min_element(prompts.begin(), prompts.end(), [](auto & a, auto & b) { return a.size() < b.size(); })->size(),
               std::max_element(prompts.begin(), prompts.end(), [](auto & a, auto & b) { return a.size() < b.size(); })->size(),
               o.n_draft, o.n_gen);
        std::stringstream sp(o.spec);
        std::string it;
        while (std::getline(sp, it, ',')) {
            int R = 0, M = 0, N = o.n_draft;
            const int nf = sscanf(it.c_str(), "%dx%dd%d", &R, &M, &N);
            if (nf < 2 || R <= 0 || M <= 0 || N < 0) { printf("bad spec config '%s'\n", it.c_str()); continue; }
            spec_pass(F, vocab, prompts, R, M, N);
        }
    }
    std::stringstream ss(o.serve || !o.spec.empty() ? std::string() : o.configs);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int R = 0, M = 0;
        if (sscanf(item.c_str(), "%dx%d", &R, &M) != 2 || R <= 0 || M <= 0) { printf("bad config '%s'\n", item.c_str()); continue; }
        config_pass(F, r, R, M);
    }

    prof_dump("first");
    pp_req q = { PP_MAGIC, PP_QUIT, 0, F.n_embd, 0 };
    send_all(F.fd, &q, sizeof(q));
    close(F.fd);
    llama_batch_free(F.b);
    llama_free(F.c);
    llama_model_free(m);
    return 0;
}

int main(int argc, char ** argv) {
    opts_t o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) die(("missing value for " + a).c_str()); return argv[++i]; };
        if      (a == "--role")      o.role      = next();
        else if (a == "-m")          o.model     = next();
        else if (a == "-s")          o.split     = std::atoi(next().c_str());
        else if (a == "-N")          o.n_layer   = std::atoi(next().c_str());
        else if (a == "-e")          o.end       = std::atoi(next().c_str());
        else if (a == "--stage-id")  o.stage_id  = std::atoi(next().c_str());
        else if (a == "-n")          o.n_gen     = std::atoi(next().c_str());
        else if (a == "-t")          o.n_threads = std::atoi(next().c_str());
        else if (a == "--n-seq")     o.n_seq     = std::atoi(next().c_str());
        else if (a == "--ctx-seq")   o.n_ctx_seq = std::atoi(next().c_str());
        else if (a == "--listen")    o.listen    = next();
        else if (a == "--next")      o.next      = next();
        else if (a == "--ref")       o.ref       = next();
        else if (a == "--configs")   o.configs   = next();
        else if (a == "--no-verify") o.verify    = false;
        else if (a == "--prof")      o.prof      = true;
        else if (a == "--prefix")    o.prefix    = std::atoi(next().c_str());
        else if (a == "--distinct")  o.distinct  = true;
        else if (a == "--kv-type")   o.kv_type   = next();
        else if (a == "--no-kvu")    o.kv_unified = false;
        else if (a == "--mmap")      o.mmap      = true;
        else if (a == "--serve")     o.serve     = true;
        else if (a == "--trace")     o.trace     = next();
        else if (a == "--events")    o.events    = next();
        else if (a == "--policies")  o.policies  = next();
        else if (a == "--warm")      o.warm      = std::atoi(next().c_str());
        else if (a == "--warm-prefix") o.warm_prefix = std::atoi(next().c_str());
        else if (a == "--warm-shared") o.warm_shared = true;
        else if (a == "--groups")    o.groups    = std::atoi(next().c_str());
        else if (a == "--inflight")  o.inflight  = std::atoi(next().c_str());
        else if (a == "--duration")  o.duration  = std::atof(next().c_str());
        else if (a == "--mtp")       o.mtp       = next();
        else if (a == "--spec")      o.spec      = next();
        else if (a == "--prompts")   o.prompts   = next();
        else if (a == "--draft")     o.n_draft   = std::atoi(next().c_str());
        else { fprintf(stderr, "unknown argument: %s\n", a.c_str()); return 1; }
    }
    if (o.model.empty()) die("-m model.gguf is required");
    llama_backend_init();
    int rc = 1;
    if      (o.role == "last")  rc = run_last(o);
    else if (o.role == "first") { if (o.next.empty() || o.ref.empty()) die("first stage needs --next and --ref"); rc = run_first(o); }
    else if (o.role == "mid")   rc = run_mid(o);
    else die("--role must be first, mid or last");
    llama_backend_free();
    return rc;
}

#pragma once
#include <cstdint>
#include <functional>
#include <vector>

namespace haro::draft {
using Token=std::uint32_t;
using Tokens=std::vector<Token>;
using Position=std::uint64_t;
struct Request {
    Position owner, epoch, target_pos;
    Token n_spec, vocab, eos, free_rows;
    Token budget=131072;
};
struct Row {
    Position owner,epoch,pos;
    std::vector<float> logits;   // target row after the normal greedy transform
    std::vector<std::uint32_t> state; // opaque rollback words, including all state planes
};
struct Commit {
    Tokens release;
    std::vector<std::uint32_t> state;
    Position stream_pos;
    Token accepted, committed_inputs, pending;
    bool eos, stopped, bypass;
};
// Own one isolated transaction. The caller joins the scout and full prefill
// on the owner thread. Reference rows are independent, never scout output.
class ColdStartVerify final {
public:
    using Batch=std::function<std::vector<Row>(const Tokens&)>;
    using Reference=std::function<Row(Token)>;
    using Stop=std::function<bool(const Tokens&)>;
    using Current=std::function<bool(const Request&)>;
    using Restore=std::function<bool(const Commit&)>;
    using Drain=std::function<void()>;
    ColdStartVerify(Request,Current,Drain);
    ~ColdStartVerify();
    ColdStartVerify(const ColdStartVerify&)=delete;
    ColdStartVerify& operator=(const ColdStartVerify&)=delete;
    void scout_complete(Position owner,Position epoch,Tokens proposal);
    void prefill_complete(Row target_zero);
    void verify_once(const Batch&,const Reference&,const Stop& stop={},bool bypass_first=false);
    // Atomically install the selected snapshot, discard later rows and advance
    // the tape. Only then can the caller observe a release vector.
    Tokens commit(const Restore&);
    void process_pending(const std::function<void(Token,Position)>&);
    void cancel() noexcept;
private:
    enum class Step { waiting, verified, pending, done, aborted };
    Request r_;
    Current current_;
    Drain drain_;
    Step step_=Step::waiting;
    bool busy_=false, cancelled_=false, drained_=false;
    Tokens x_;
    Row zero_{};
    Commit result_{};
    void live() const;
    void drain() noexcept;
    void transition(Step,Step,const std::function<void()>&);
    Token validate_row(const Row&,Token offset) const;
};
std::vector<Position> scout_positions(Position prompt_size,Position query_begin);
} // namespace haro::draft

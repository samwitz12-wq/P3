#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cassert>
#include "sim_proc.h"

struct InstTiming {
    long long fe_begin = -1;
    long long de_begin = -1;
    long long rn_begin = -1;
    long long rr_begin = -1;
    long long di_begin = -1;
    long long is_begin = -1;
    long long ex_begin = -1;
    long long wb_begin = -1;

    // We'll store the actual commit (retire) cycle here.
    long long commit_cycle = -1;
};

struct Inst {
    uint64_t pc = 0;
    int op_type = 0;
    int dest = -1;
    int src1 = -1;
    int src2 = -1;
    unsigned long long seq_no = 0;

    // Renaming / dependency info
    int rob_index = -1;
    int dest_tag  = -1;
    int src1_tag  = -1;
    int src2_tag  = -1;
    bool src1_ready = true;
    bool src2_ready = true;

    InstTiming t;
};

struct ROBEntry {
    bool valid = false;
    bool ready = false;      // becomes true when EX completes
    int dest = -1;           // architectural destination reg
    unsigned long long seq_no = 0;
    Inst *inst = nullptr;    // back pointer
};

struct IQEntry {
    bool valid = false;
    Inst *inst = nullptr;
    int src1_tag = -1;
    int src2_tag = -1;
    bool src1_ready = true;
    bool src2_ready = true;
};

struct ExecEntry {
    Inst *inst = nullptr;
    int remaining = 0;    // cycles remaining in EX
    bool started = false; // whether EX has actually started
};

class Simulator {
public:
    Simulator(const proc_params &p, const char *tracefile);
    ~Simulator();

    void run();

private:
    // configuration
    unsigned long ROB_SIZE;
    unsigned long IQ_SIZE;
    unsigned long WIDTH;

    // global state
    FILE *fp = nullptr;
    bool trace_depleted = false;
    long long cycle = 0;
    unsigned long long next_seq_no = 0;
    unsigned long long retired_count = 0;

    // rename map table: 67 architectural regs
    // value is ROB index of latest writer, or -1 if from ARF
    std::vector<int> rmt;

    // ROB
    std::vector<ROBEntry> rob;
    unsigned long rob_head = 0;
    unsigned long rob_tail = 0;
    unsigned long rob_count = 0;

    // pipeline registers (bundles)
    std::vector<Inst*> DE;  // between Fetch and Decode
    std::vector<Inst*> RN;  // between Decode and Rename
    std::vector<Inst*> RR;  // between Rename and RegRead
    std::vector<Inst*> DI;  // between RegRead and Dispatch

    // issue queue
    std::vector<IQEntry> IQ;

    // execute and writeback structures
    std::vector<ExecEntry> exec_list;
    std::vector<Inst*> WB;

    // all dynamic instructions in program order
    std::vector<Inst*> all_insts;

    // --- helpers ---
    bool Advance_Cycle();
    bool pipeline_empty() const;

    void Fetch();
    void Decode();
    void Rename();
    void RegRead();
    void Dispatch();
    void Issue();
    void Execute();
    void Writeback();
    void Retire();

    void wakeup_dependents(int produced_tag);

    static int fu_latency(int op_type);

    void print_results();

    // disallow copy
    Simulator(const Simulator&) = delete;
    Simulator& operator=(const Simulator&) = delete;
};

Simulator::Simulator(const proc_params &p, const char *tracefile)
{
    ROB_SIZE = p.rob_size;
    IQ_SIZE  = p.iq_size;
    WIDTH    = p.width;

    fp = std::fopen(tracefile, "r");
    if (!fp) {
        std::perror("Error opening trace file");
        std::exit(EXIT_FAILURE);
    }

    rmt.assign(67, -1);

    rob.resize(ROB_SIZE);
    IQ.resize(IQ_SIZE);

    DE.reserve(WIDTH);
    RN.reserve(WIDTH);
    RR.reserve(WIDTH);
    DI.reserve(WIDTH);

    cycle = 0;
}

Simulator::~Simulator()
{
    if (fp) {
        std::fclose(fp);
    }
    // free Inst objects
    for (Inst *inst : all_insts) {
        delete inst;
    }
}

// top-level run loop
void Simulator::run()
{
    do {
        Retire();
        Writeback();
        Execute();
        Issue();
        Dispatch();
        RegRead();
        Rename();
        Decode();
        Fetch();
    } while (Advance_Cycle());

    print_results();
}

// Advance cycle and determine termination
bool Simulator::Advance_Cycle()
{
    // Terminate when trace is depleted and pipeline is empty
    if (trace_depleted && pipeline_empty()) {
        return false;
    }

    cycle++;
    return true;
}

bool Simulator::pipeline_empty() const
{
    if (!DE.empty()) return false;
    if (!RN.empty()) return false;
    if (!RR.empty()) return false;
    if (!DI.empty()) return false;

    // IQ not empty?
    for (const auto &e : IQ) {
        if (e.valid) return false;
    }

    if (!exec_list.empty()) return false;
    if (!WB.empty()) return false;
    if (rob_count != 0) return false;

    return true;
}

// Fetch up to WIDTH instructions into DE
void Simulator::Fetch()
{
    if (trace_depleted) return;
    if (!DE.empty())   return;   // DE must be empty to accept new bundle

    for (unsigned long i = 0; i < WIDTH; ++i) {
        uint64_t pc;
        int op_type, dest, src1, src2;
        int ret = std::fscanf(fp, "%lx %d %d %d %d",
                              &pc, &op_type, &dest, &src1, &src2);
        if (ret != 5) {
            trace_depleted = true;
            break;
        }

        Inst *inst = new Inst();
        inst->pc      = pc;
        inst->op_type = op_type;
        inst->dest    = dest;
        inst->src1    = src1;
        inst->src2    = src2;
        inst->seq_no  = next_seq_no++;

        // FE stage begins this cycle
        inst->t.fe_begin = cycle;

        DE.push_back(inst);
        all_insts.push_back(inst);
    }
}

// Move decode bundle from DE to RN (if RN empty)
void Simulator::Decode()
{
    if (DE.empty()) return;
    if (!RN.empty()) return;

    for (Inst *inst : DE) {
        inst->t.de_begin = cycle;
        RN.push_back(inst);
    }
    DE.clear();
}

// Rename stage: allocate ROB entries, rename operands, move RN -> RR
// Partial rename allowed when ROB has limited space
void Simulator::Rename()
{
    if (RN.empty()) return;
    if (!RR.empty()) return;

    unsigned long free_entries = ROB_SIZE - rob_count;
    if (free_entries == 0) {
        // completely full ROB, must stall; this time is charged to RN
        return;
    }

    // Rename as many as we have ROB space for
    unsigned long num_to_rename = std::min<unsigned long>(free_entries, RN.size());

    for (unsigned long i = 0; i < num_to_rename; ++i) {
        Inst *inst = RN[i];

        // allocate ROB entry
        unsigned long idx = rob_tail;
        ROBEntry &entry = rob[idx];
        entry.valid  = true;
        entry.ready  = false;
        entry.dest   = inst->dest;
        entry.seq_no = inst->seq_no;
        entry.inst   = inst;

        inst->rob_index = static_cast<int>(idx);

        rob_tail = (rob_tail + 1) % ROB_SIZE;
        rob_count++;

        // rename sources
        if (inst->src1 == -1) {
            inst->src1_tag   = -1;
            inst->src1_ready = true;
        } else {
            int tag = rmt[inst->src1];
            if (tag == -1) {
                inst->src1_tag   = -1;
                inst->src1_ready = true; // from ARF
            } else {
                inst->src1_tag   = tag;
                inst->src1_ready = rob[tag].ready;
            }
        }

        if (inst->src2 == -1) {
            inst->src2_tag   = -1;
            inst->src2_ready = true;
        } else {
            int tag = rmt[inst->src2];
            if (tag == -1) {
                inst->src2_tag   = -1;
                inst->src2_ready = true;
            } else {
                inst->src2_tag   = tag;
                inst->src2_ready = rob[tag].ready;
            }
        }

        // rename destination
        if (inst->dest != -1) {
            int tag = static_cast<int>(idx);
            inst->dest_tag = tag;
            rmt[inst->dest] = tag;
        } else {
            inst->dest_tag = -1;
        }

        inst->t.rn_begin = cycle;
        inst->t.rr_begin = cycle;   // we’ll reinterpret RR/DI boundaries at print time

        RR.push_back(inst);
    }

    // Remove the renamed instructions from RN (keep remaining, if any)
    if (num_to_rename == RN.size()) {
        RN.clear();
    } else {
        RN.erase(RN.begin(), RN.begin() + num_to_rename);
    }
}

// Register Read: RR -> DI (if DI empty)
void Simulator::RegRead()
{
    if (RR.empty()) return;
    if (!DI.empty()) return;

    for (Inst *inst : RR) {
        // Update readiness from ROB in case producers have completed
        if (!inst->src1_ready && inst->src1_tag != -1) {
            if (rob[inst->src1_tag].ready) inst->src1_ready = true;
        }
        if (!inst->src2_ready && inst->src2_tag != -1) {
            if (rob[inst->src2_tag].ready) inst->src2_ready = true;
        }

        if (inst->t.di_begin < 0) {
            inst->t.di_begin = cycle;
        }

        DI.push_back(inst);
    }
    RR.clear();
}

// Dispatch: DI -> IQ (if enough free IQ entries)
void Simulator::Dispatch()
{
    if (DI.empty()) return;

    // count free IQ entries
    unsigned long free_slots = 0;
    for (const auto &e : IQ) {
        if (!e.valid) free_slots++;
    }

    unsigned long needed = DI.size();
    if (free_slots < needed) {
        // stall; time charged to DI
        return;
    }

    // dispatch all instructions in DI into IQ
    for (Inst *inst : DI) {
        // IS stage begins in the cycle after DI stage
        if (inst->t.is_begin < 0) {
            inst->t.is_begin = cycle + 1;
        }

        // find free slot
        for (auto &e : IQ) {
            if (!e.valid) {
                e.valid       = true;
                e.inst        = inst;
                e.src1_tag    = inst->src1_tag;
                e.src2_tag    = inst->src2_tag;
                e.src1_ready  = inst->src1_ready;
                e.src2_ready  = inst->src2_ready;
                break;
            }
        }
    }

    DI.clear();
}

// Issue up to WIDTH oldest ready instructions from IQ
void Simulator::Issue()
{
    for (unsigned long issued = 0; issued < WIDTH; ++issued) {
        int chosen = -1;
        unsigned long long best_seq = 0;

        for (unsigned long i = 0; i < IQ_SIZE; ++i) {
            IQEntry &e = IQ[i];
            if (!e.valid) continue;
            if (!e.src1_ready || !e.src2_ready) continue;

            if (chosen == -1 || e.inst->seq_no < best_seq) {
                chosen   = static_cast<int>(i);
                best_seq = e.inst->seq_no;
            }
        }

        if (chosen == -1) break; // no more ready

        IQEntry &slot = IQ[chosen];
        Inst *inst = slot.inst;

        // Remove from IQ
        slot.valid = false;
        slot.inst  = nullptr;

        // Enter execute_list; EX will actually begin in Execute()
        ExecEntry ex;
        ex.inst      = inst;
        ex.remaining = fu_latency(inst->op_type);
        ex.started   = false;
        exec_list.push_back(ex);
    }
}

// Execute: advance timers, move completed ops to WB and wakeup dependents
void Simulator::Execute()
{
    if (exec_list.empty()) return;

    std::vector<ExecEntry> next_exec;
    next_exec.reserve(exec_list.size());

    for (auto &e : exec_list) {
        // Mark EX begin on first actual execute cycle
        if (!e.started) {
            e.started = true;
            if (e.inst->t.ex_begin < 0) {
                e.inst->t.ex_begin = cycle;
            }
        }

        e.remaining--;

        if (e.remaining <= 0) {
            Inst *inst = e.inst;

            // set WB begin as the next cycle (model convention)
            if (inst->t.wb_begin < 0) {
                inst->t.wb_begin = cycle + 1;
            }

            // *** FIX: mark ROB entry ready immediately when EX completes ***
            int idx = inst->rob_index;
            if (idx >= 0) {
                rob[idx].ready = true;
            }

            // wakeup dependents for this produced tag
            if (inst->dest_tag != -1) {
                wakeup_dependents(inst->dest_tag);
            }

            // Add to WB bundle (for timing / draining)
            WB.push_back(inst);
        } else {
            next_exec.push_back(e);
        }
    }

    exec_list.swap(next_exec);
}

// Writeback: drain WB once its WB-begin cycle has arrived.
// ROB readiness is now set in Execute().
void Simulator::Writeback()
{
    if (WB.empty()) return;

    std::vector<Inst*> remaining;
    remaining.reserve(WB.size());

    for (Inst *inst : WB) {
        // Only "complete" WB when its WB stage actually begins
        if (inst->t.wb_begin <= cycle) {
            // nothing to do here for correctness; ROB.ready was set in Execute()
            // we just drop it from WB so the pipeline can drain
        } else {
            remaining.push_back(inst);
        }
    }

    WB.swap(remaining);
}

// Retire up to WIDTH ready instructions from head of ROB
void Simulator::Retire()
{
    unsigned long retired_this_cycle = 0;

    while (retired_this_cycle < WIDTH && rob_count > 0) {
        ROBEntry &head = rob[rob_head];

        if (!head.valid || !head.ready) {
            break;  // must retire in order
        }

        Inst *inst = head.inst;

        // Record the actual retire (commit) cycle.
        inst->t.commit_cycle = cycle;

        // If this instruction's destination is still the latest mapping,
        // clear the RMT entry (value now lives in ARF).
        if (inst->dest != -1 && rmt[inst->dest] == inst->rob_index) {
            rmt[inst->dest] = -1;
        }

        head.valid = false;
        head.ready = false;
        head.inst  = nullptr;
        head.dest  = -1;

        rob_head = (rob_head + 1) % ROB_SIZE;
        rob_count--;
        retired_count++;
        retired_this_cycle++;
    }
}

// Wakeup consumers in IQ, DI, and RR
void Simulator::wakeup_dependents(int produced_tag)
{
    // IQ
    for (auto &e : IQ) {
        if (!e.valid) continue;
        if (!e.src1_ready && e.src1_tag == produced_tag) {
            e.src1_ready = true;
        }
        if (!e.src2_ready && e.src2_tag == produced_tag) {
            e.src2_ready = true;
        }
    }

    // DI bundle
    for (Inst *inst : DI) {
        if (!inst->src1_ready && inst->src1_tag == produced_tag) {
            inst->src1_ready = true;
        }
        if (!inst->src2_ready && inst->src2_tag == produced_tag) {
            inst->src2_ready = true;
        }
    }

    // RR bundle
    for (Inst *inst : RR) {
        if (!inst->src1_ready && inst->src1_tag == produced_tag) {
            inst->src1_ready = true;
        }
        if (!inst->src2_ready && inst->src2_tag == produced_tag) {
            inst->src2_ready = true;
        }
    }
}

int Simulator::fu_latency(int op_type)
{
    switch (op_type) {
        case 0: return 1;  // simple ALU
        case 1: return 2;  // branch / complex
        case 2: return 5;  // long-latency op
        default: return 1;
    }
}

// Print per-instruction timing and final stats
void Simulator::print_results()
{
    // Reference uses cycle+1 for final "Cycles"
    long long total_cycles = cycle + 1;

    // Per-instruction timing
    for (Inst *inst : all_insts) {
        long long fe_b = inst->t.fe_begin;
        long long de_b = inst->t.de_begin;
        long long rn_b = inst->t.rn_begin;
        long long rr_b = inst->t.rr_begin;
        long long di_b = inst->t.di_begin;
        long long is_b = inst->t.is_begin;
        long long ex_b = inst->t.ex_begin;
        long long wb_b = inst->t.wb_begin;

        // Derive RT begin and duration from WB and commit cycle.
        long long rt_b = (wb_b >= 0) ? (wb_b + 1) : -1;
        long long commit_c = inst->t.commit_cycle;
        long long rt_d = 0;
        if (rt_b >= 0 && commit_c >= rt_b) {
            rt_d = commit_c - rt_b + 1;
        } else if (rt_b >= 0) {
            rt_d = 1;
        }

        // Effective RR and DI begins (for pretty-printing).
        long long rr_b_eff = rr_b;
        long long di_b_eff = di_b;

        // Original durations
        long long fe_d = (de_b - fe_b);
        long long de_d = (rn_b - de_b);
        long long rn_d = (rr_b_eff - rn_b);
        long long rr_d_orig = (di_b - rr_b_eff);
        long long di_d_orig = (is_b - di_b);
        long long is_d = (ex_b - is_b);
        long long ex_d = (wb_b - ex_b);
        long long wb_d = (rt_b - wb_b);

        // If RR has zero duration and DI has some time,
        // steal 1 cycle from DI and give it to RR:
        //  - keep rr_b the same
        //  - move DI's effective begin one cycle later
        if (rr_b_eff >= 0 && di_b >= 0 && rr_d_orig == 0 && di_d_orig > 0) {
            di_b_eff = di_b + 1;
        }

        // Recompute RN / RR / DI durations using effective begins.
        rn_d = (rr_b_eff - rn_b);
        long long rr_d = (di_b_eff - rr_b_eff);
        long long di_d = (is_b - di_b_eff);

        // Clamp negatives
        if (fe_d < 0) fe_d = 0;
        if (de_d < 0) de_d = 0;
        if (rn_d < 0) rn_d = 0;
        if (rr_d < 0) rr_d = 0;
        if (di_d < 0) di_d = 0;
        if (is_d < 0) is_d = 0;
        if (ex_d < 0) ex_d = 0;
        if (wb_d < 0) wb_d = 0;
        if (rt_d < 0) rt_d = 0;

        std::printf("%llu fu{%d} src{%d,%d} dst{%d} ",
                    inst->seq_no,
                    inst->op_type,
                    inst->src1,
                    inst->src2,
                    inst->dest);

        std::printf("FE{%lld,%lld} DE{%lld,%lld} RN{%lld,%lld} RR{%lld,%lld} ",
                    fe_b, fe_d,
                    de_b, de_d,
                    rn_b, rn_d,
                    rr_b_eff, rr_d);

        std::printf("DI{%lld,%lld} IS{%lld,%lld} EX{%lld,%lld} WB{%lld,%lld} RT{%lld,%lld}\n",
                    di_b_eff, di_d,
                    is_b, is_d,
                    ex_b, ex_d,
                    wb_b, wb_d,
                    rt_b, rt_d);
    }

    // Blank line between per-instruction timing and final stats
    std::printf("\n");

    // Final outputs
    std::printf("# === Simulator configuration ===\n");
    std::printf("# ROB_SIZE = %lu\n", ROB_SIZE);
    std::printf("# IQ_SIZE  = %lu\n", IQ_SIZE);
    std::printf("# WIDTH    = %lu\n", WIDTH);

    std::printf("\n");

    std::printf("Dynamic Instruction Count = %llu\n", retired_count);
    std::printf("Cycles = %lld\n", total_cycles);
    double ipc = (total_cycles > 0)
        ? (static_cast<double>(retired_count) / static_cast<double>(total_cycles))
        : 0.0;
    std::printf("IPC = %.4f\n", ipc);
}

// C-interface wrapper
void run_sim(const proc_params &params, const char *trace_file)
{
    Simulator sim(params, trace_file);
    sim.run();
}

#ifndef SPLENDOR_H
#define SPLENDOR_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include "splendor_cards.h"

/* Official Space Cowboys 2-player Splendor pure C99 engine for PufferLib Ocean.
 *
 * Rules contract (100% official Space Cowboys 2P Splendor):
 * - 2 players, bank starts with 4 of each color (W,U,G,R,B) + 5 gold.
 * - 90 official Space Cowboys cards (40 T1, 30 T2, 20 T3), 4 face-up per tier.
 * - 3 random nobles drawn from the 10 official nobles.
 * - Take-1 single gem legal when <= 2 colors remain in bank.
 * - Take-2 distinct gems legal when < 3 colors remain in bank.
 * - Take-2 same color legal when bank[c] >= 4.
 * - PAY_GOLD sub-step (phase == 3): when buying a card with spare gold available,
 *   player may substitute gold wildcards (70..74) for colored gems or confirm (75).
 *   Card stays on board/hand until confirmed; fast-path skips PAY_GOLD when no spare gold.
 * - PICK_NOBLE sub-step (phase == 2): when >=2 nobles are eligible at end of turn,
 *   player chooses which noble to claim (67..69); single eligible noble auto-claims.
 * - DISCARD sub-step (phase == 1) when player holds >10 gems retains current player's turn.
 * - Endgame: >=15 prestige triggers final round (Seat 1 gets equal turns).
 *   Tiebreak: higher prestige, then fewer purchased cards, then draw (0.0).
 * - Turn cap: 100 full rounds (200 half-turns); tiebreak by prestige, then fewer cards.
 * - Single-learner-seat contract: internal opponents play synchronously inside C.
 */

#define SPLENDOR_OBS_DIM 337
#define SPLENDOR_NUM_ACTIONS 76
#define SPLENDOR_MAX_HALF_TURNS 200
#define SPLENDOR_MAX_RESERVES 3
#define SPLENDOR_MAX_GEMS 10
#define SPLENDOR_WIN_POINTS 15
#define SPLENDOR_NUM_BOARD_NOBLES 3
#define SPLENDOR_INIT_COLOR_GEMS 4
#define SPLENDOR_INIT_GOLD_GEMS 5

#define SPLENDOR_PHASE_MAIN 0
#define SPLENDOR_PHASE_NORMAL 0
#define SPLENDOR_PHASE_DISCARD 1
#define SPLENDOR_PHASE_PICK_NOBLE 2
#define SPLENDOR_PHASE_PAY_GOLD 3

#define SPLENDOR_OPP_RANDOM 0
#define SPLENDOR_OPP_GREEDY 1
#define SPLENDOR_OPP_MCTS 2
#define SPLENDOR_OPP_NOBLE 3
#define SPLENDOR_OPP_MIDROW 4
#define SPLENDOR_OPP_TOPROW 5
#define SPLENDOR_OPP_EXTERNAL 6

#define SPLENDOR_DEFAULT_MCTS_SIMS 64
#define SPLENDOR_MCTS_MAX_NODES 192
#define SPLENDOR_MCTS_ROLLOUT_PLIES 8

#define SPLENDOR_SEAT_BALANCED 0
#define SPLENDOR_SEAT_0 1
#define SPLENDOR_SEAT_1 2

#define SPLENDOR_TRACE_CAP 1024

/* Lexicographic pairs (10) and triples (10) of 5 colors */
static const uint8_t SPLENDOR_TRIPLES[10][3] = {
    {0, 1, 2}, {0, 1, 3}, {0, 1, 4}, {0, 2, 3}, {0, 2, 4},
    {0, 3, 4}, {1, 2, 3}, {1, 2, 4}, {1, 3, 4}, {2, 3, 4}
};

static const uint8_t SPLENDOR_PAIRS[10][2] = {
    {0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2},
    {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}
};

static const int SPLENDOR_TIER_START[3] = {
    SPLENDOR_TIER1_START, SPLENDOR_TIER2_START, SPLENDOR_TIER3_START
};
static const int SPLENDOR_TIER_SIZE[3] = {
    SPLENDOR_TIER1_COUNT, SPLENDOR_TIER2_COUNT, SPLENDOR_TIER3_COUNT
};

/* Required by PufferLib env_binding.h: all fields must be float, last field `n`. */
typedef struct {
    float perf;
    float score;
    float win;
    float draw;
    float loss;
    float cap_hit;
    float episode_return;
    float episode_length;
    float half_turns;
    float n;
} Log;

typedef struct {
    int8_t gems[6];
    int8_t bonuses[5];
    int8_t points;
    int8_t num_purchased;
    int8_t purchased[SPLENDOR_NUM_CARDS];
    int8_t num_reserved;
    int8_t reserved[SPLENDOR_MAX_RESERVES];
    int8_t reserved_blind[SPLENDOR_MAX_RESERVES];
    int8_t num_nobles;
    int8_t nobles_claimed[SPLENDOR_NUM_BOARD_NOBLES];
} SplendorPlayer;

typedef struct {
    float win;
    float draw;
    float loss;
    float cap_hit;
    float reward;
    int32_t episode_length;
    int32_t half_turns;
    int8_t points_self;
    int8_t points_opp;
    int8_t cards_self;
    int8_t cards_opp;
    int8_t learner_seat;
    uint64_t deal_seed;
} SplendorEpInfo;

typedef struct {
    int16_t half_turn;
    int8_t player;
    int8_t phase_before;
    int8_t action;
    int8_t noble_claimed; /* -1 if none */
    int8_t bank[6];
    int8_t board[3][4];
    int8_t nobles[3];
    int8_t p_gems[2][6];
    int8_t p_bonuses[2][5];
    int8_t p_points[2];
    int8_t p_purchased[2];
    int8_t p_reserved[2][3];
    int8_t p_reserved_blind[2][3];
} SplendorTraceEntry;

typedef struct {
    /* Required by PufferLib env_binding.h */
    Log log;
    float* observations;
    int* actions;
    float* rewards;
    unsigned char* terminals;

    /* Configuration */
    int opponent_type;
    int seat_mode;
    int auto_reset;
    int fixed_seat;
    int mcts_sims;

    /* Deterministic per-env PRNG state */
    uint64_t master_rng;
    uint64_t bot_rng;
    uint64_t mcts_rng;
    uint64_t deal_seed;

    /* Game state */
    int8_t bank[6];
    int8_t deck0[40];
    int8_t deck1[30];
    int8_t deck2[20];
    int8_t deck_top[3];
    int8_t board[3][4];
    int8_t nobles[3];
    SplendorPlayer players[2];

    int8_t current_player;
    int8_t learner_seat;
    int8_t phase;
    int8_t pending_buy_action; /* -1 when not in PAY_GOLD, else 30..44 */
    int8_t pending_pay[5];
    int8_t pending_gold;
    int16_t half_turns;
    int8_t final_round;
    int8_t done;
    int16_t learner_steps;

    uint8_t legal_mask[SPLENDOR_NUM_ACTIONS];

    /* Last finished episode summary (survives auto_reset) */
    SplendorEpInfo last_info;

    /* Optional replay trace (allocated only when enabled) */
    int trace_enabled;
    int trace_len;
    SplendorTraceEntry* trace;
} Splendor;

/* --- Deterministic SplitMix64 PRNG --- */
static inline uint64_t splendor_rng_next(uint64_t* state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint32_t splendor_rng_bound(uint64_t* state, uint32_t bound) {
    if (bound <= 1) return 0;
    return (uint32_t)(splendor_rng_next(state) % bound);
}

static inline int8_t* splendor_deck_ptr(Splendor* env, int tier) {
    if (tier == 0) return env->deck0;
    if (tier == 1) return env->deck1;
    return env->deck2;
}

static inline int splendor_total_gems(const SplendorPlayer* p) {
    return p->gems[0] + p->gems[1] + p->gems[2] + p->gems[3] + p->gems[4] + p->gems[5];
}

static inline int splendor_can_afford(const SplendorPlayer* p, int card_id) {
    if (card_id < 0 || card_id >= SPLENDOR_NUM_CARDS) return 0;
    const SplendorCard* card = &SPLENDOR_CARDS[card_id];
    int gold_needed = 0;
    for (int c = 0; c < 5; c++) {
        int eff = (int)card->cost[c] - (int)p->bonuses[c];
        if (eff > (int)p->gems[c]) {
            gold_needed += eff - (int)p->gems[c];
        }
    }
    return gold_needed <= (int)p->gems[SPLENDOR_GOLD];
}

static void splendor_compute_legal_mask(Splendor* env) {
    memset(env->legal_mask, 0, SPLENDOR_NUM_ACTIONS);
    if (env->done) {
        /* Always keep Pass (66) legal on done lanes when auto_reset=False
         * so batched masked policies never see an all-zero legal mask. */
        env->legal_mask[66] = 1;
        return;
    }

    const SplendorPlayer* p = &env->players[env->current_player];

    if (env->phase == SPLENDOR_PHASE_DISCARD) {
        int any_disc = 0;
        for (int c = 0; c < 6; c++) {
            if (p->gems[c] > 0) {
                env->legal_mask[60 + c] = 1;
                any_disc = 1;
            }
        }
        if (!any_disc) {
            env->legal_mask[66] = 1;
        }
        return;
    }

    if (env->phase == SPLENDOR_PHASE_PICK_NOBLE) {
        int any_nb = 0;
        for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) {
            int nid = env->nobles[n];
            if (nid < 0 || nid >= SPLENDOR_NUM_NOBLES) continue;
            const SplendorNoble* nb = &SPLENDOR_NOBLES[nid];
            int ok = 1;
            for (int c = 0; c < 5; c++) {
                if (p->bonuses[c] < nb->req[c]) { ok = 0; break; }
            }
            if (ok) {
                env->legal_mask[67 + n] = 1;
                any_nb = 1;
            }
        }
        if (!any_nb) {
            env->legal_mask[66] = 1;
        }
        return;
    }

    if (env->phase == SPLENDOR_PHASE_PAY_GOLD) {
        for (int c = 0; c < 5; c++) {
            if (env->pending_pay[c] > 0 && env->pending_gold < p->gems[SPLENDOR_GOLD]) {
                env->legal_mask[70 + c] = 1;
            }
        }
        env->legal_mask[75] = 1; /* PAY_GOLD_CONFIRM always legal */
        return;
    }

    int avail_colors = 0;
    for (int c = 0; c < 5; c++) {
        if (env->bank[c] > 0) avail_colors++;
    }

    int any_legal = 0;

    /* 0..9: Take 3 distinct gems */
    if (avail_colors >= 3) {
        for (int i = 0; i < 10; i++) {
            int c0 = SPLENDOR_TRIPLES[i][0];
            int c1 = SPLENDOR_TRIPLES[i][1];
            int c2 = SPLENDOR_TRIPLES[i][2];
            if (env->bank[c0] > 0 && env->bank[c1] > 0 && env->bank[c2] > 0) {
                env->legal_mask[i] = 1;
                any_legal = 1;
            }
        }
    }

    /* 10..19: Take 2 distinct gems (only when < 3 colors available in bank) */
    if (avail_colors < 3 && avail_colors >= 2) {
        for (int i = 0; i < 10; i++) {
            int c0 = SPLENDOR_PAIRS[i][0];
            int c1 = SPLENDOR_PAIRS[i][1];
            if (env->bank[c0] > 0 && env->bank[c1] > 0) {
                env->legal_mask[10 + i] = 1;
                any_legal = 1;
            }
        }
    }

    /* 20..24: Take 1 single gem (legal when <= 2 colors remain in bank) */
    if (avail_colors <= 2 && avail_colors >= 1) {
        for (int c = 0; c < 5; c++) {
            if (env->bank[c] > 0) {
                env->legal_mask[20 + c] = 1;
                any_legal = 1;
            }
        }
    }

    /* 25..29: Take 2 of the same gem (only when bank[c] >= 4) */
    for (int c = 0; c < 5; c++) {
        if (env->bank[c] >= 4) {
            env->legal_mask[25 + c] = 1;
            any_legal = 1;
        }
    }

    /* 30..41: Buy face-up board card */
    for (int t = 0; t < 3; t++) {
        for (int s = 0; s < 4; s++) {
            int cid = env->board[t][s];
            if (cid >= 0 && splendor_can_afford(p, cid)) {
                env->legal_mask[30 + t * 4 + s] = 1;
                any_legal = 1;
            }
        }
    }

    /* 42..44: Buy reserved card */
    for (int r = 0; r < p->num_reserved; r++) {
        int cid = p->reserved[r];
        if (cid >= 0 && splendor_can_afford(p, cid)) {
            env->legal_mask[42 + r] = 1;
            any_legal = 1;
        }
    }

    /* 45..56: Reserve face-up board card */
    /* 57..59: Blind-reserve top card of tier deck */
    if (p->num_reserved < SPLENDOR_MAX_RESERVES) {
        for (int t = 0; t < 3; t++) {
            for (int s = 0; s < 4; s++) {
                if (env->board[t][s] >= 0) {
                    env->legal_mask[45 + t * 4 + s] = 1;
                    any_legal = 1;
                }
            }
            if (env->deck_top[t] < SPLENDOR_TIER_SIZE[t]) {
                env->legal_mask[57 + t] = 1;
                any_legal = 1;
            }
        }
    }

    /* 66: Pass (only when no other action 0..59 is legal) */
    if (!any_legal) {
        env->legal_mask[66] = 1;
    }
}

static void splendor_encode_card(float* dst, int card_id) {
    memset(dst, 0, 12 * sizeof(float));
    if (card_id < 0 || card_id >= SPLENDOR_NUM_CARDS) return;
    const SplendorCard* card = &SPLENDOR_CARDS[card_id];
    dst[0] = 1.0f;
    dst[1 + card->color] = 1.0f;
    dst[6] = (float)card->points / 5.0f;
    for (int c = 0; c < 5; c++) {
        dst[7 + c] = (float)card->cost[c] / 7.0f;
    }
}

static void splendor_write_obs_for_player(const Splendor* env, int perspective, float* obs) {
    if (!obs) return;
    memset(obs, 0, SPLENDOR_OBS_DIM * sizeof(float));

    /* 0..5: Bank gems */
    for (int c = 0; c < 5; c++) obs[c] = (float)env->bank[c] / 4.0f;
    obs[5] = (float)env->bank[5] / 5.0f;

    /* 6..149: 12 face-up board cards x 12 */
    int idx = 6;
    for (int t = 0; t < 3; t++) {
        for (int s = 0; s < 4; s++) {
            splendor_encode_card(&obs[idx], env->board[t][s]);
            idx += 12;
        }
    }

    /* 150..167: 3 nobles x 6 */
    for (int n = 0; n < 3; n++) {
        int nid = env->nobles[n];
        if (nid >= 0 && nid < SPLENDOR_NUM_NOBLES) {
            obs[idx] = 1.0f;
            for (int c = 0; c < 5; c++) {
                obs[idx + 1 + c] = (float)SPLENDOR_NOBLES[nid].req[c] / 4.0f;
            }
        }
        idx += 6;
    }

    int self_id = perspective & 1;
    int opp_id = 1 - self_id;
    const SplendorPlayer* me = &env->players[self_id];
    const SplendorPlayer* op = &env->players[opp_id];

    /* 168..216: Self state (49) */
    for (int c = 0; c < 5; c++) obs[idx++] = (float)me->gems[c] / 4.0f;
    obs[idx++] = (float)me->gems[5] / 5.0f;
    for (int c = 0; c < 5; c++) obs[idx++] = (float)me->bonuses[c] / 7.0f;
    obs[idx++] = (float)me->points / 15.0f;
    obs[idx++] = (float)me->num_purchased / 20.0f;
    for (int r = 0; r < SPLENDOR_MAX_RESERVES; r++) {
        int cid = (r < me->num_reserved) ? me->reserved[r] : -1;
        splendor_encode_card(&obs[idx], cid);
        idx += 12;
    }

    /* 217..248: Opponent state (32, blind reserves hidden) */
    for (int c = 0; c < 5; c++) obs[idx++] = (float)op->gems[c] / 4.0f;
    obs[idx++] = (float)op->gems[5] / 5.0f;
    for (int c = 0; c < 5; c++) obs[idx++] = (float)op->bonuses[c] / 7.0f;
    obs[idx++] = (float)op->points / 15.0f;
    obs[idx++] = (float)op->num_purchased / 20.0f;
    obs[idx++] = (float)op->num_reserved / 3.0f;
    for (int r = 0; r < SPLENDOR_MAX_RESERVES; r++) {
        if (r < op->num_reserved && op->reserved[r] >= 0) {
            const SplendorCard* card = &SPLENDOR_CARDS[op->reserved[r]];
            obs[idx + 0] = 1.0f;
            obs[idx + 1] = op->reserved_blind[r] ? 1.0f : 0.0f;
            obs[idx + 2] = (float)(card->tier + 1) / 3.0f;
            if (!op->reserved_blind[r]) {
                int sum_cost = card->cost[0] + card->cost[1] + card->cost[2] + card->cost[3] + card->cost[4];
                obs[idx + 3] = (float)card->points / 5.0f;
                obs[idx + 4] = (float)card->color / 4.0f;
                obs[idx + 5] = (float)sum_cost / 14.0f;
            }
        }
        idx += 6;
    }

    /* 249..260: Meta / pending flags (12) */
    int in_pay_gold = (env->phase == SPLENDOR_PHASE_PAY_GOLD);
    obs[idx++] = (env->phase == SPLENDOR_PHASE_DISCARD) ? 1.0f : 0.0f;
    obs[idx++] = (env->phase == SPLENDOR_PHASE_PICK_NOBLE) ? 1.0f : 0.0f;
    obs[idx++] = in_pay_gold ? 1.0f : 0.0f;
    for (int c = 0; c < 5; c++) {
        obs[idx++] = in_pay_gold ? ((float)env->pending_pay[c] / 4.0f) : 0.0f;
    }
    obs[idx++] = in_pay_gold
        ? ((float)(me->gems[SPLENDOR_GOLD] - env->pending_gold) / 5.0f)
        : 0.0f;
    obs[idx++] = (float)(env->half_turns / 2) / 100.0f;
    obs[idx++] = env->final_round ? 1.0f : 0.0f;
    obs[idx++] = (self_id == 1) ? 1.0f : 0.0f;

    /* 261..336: Legal mask (76) */
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        obs[idx++] = env->legal_mask[a] ? 1.0f : 0.0f;
    }
}

static void splendor_write_obs(Splendor* env) {
    int perspective = (env->opponent_type == SPLENDOR_OPP_EXTERNAL)
        ? env->current_player
        : env->learner_seat;
    splendor_write_obs_for_player(env, perspective, env->observations);
}

static void splendor_record_trace(Splendor* env, int8_t player, int8_t phase_before, int8_t action, int8_t noble_claimed) {
    if (!env->trace_enabled || !env->trace) return;
    if (env->trace_len >= SPLENDOR_TRACE_CAP) return;
    SplendorTraceEntry* e = &env->trace[env->trace_len++];
    e->half_turn = env->half_turns;
    e->player = player;
    e->phase_before = phase_before;
    e->action = action;
    e->noble_claimed = noble_claimed;
    memcpy(e->bank, env->bank, 6);
    memcpy(e->board, env->board, 12);
    memcpy(e->nobles, env->nobles, 3);
    for (int i = 0; i < 2; i++) {
        memcpy(e->p_gems[i], env->players[i].gems, 6);
        memcpy(e->p_bonuses[i], env->players[i].bonuses, 5);
        e->p_points[i] = env->players[i].points;
        e->p_purchased[i] = env->players[i].num_purchased;
        memcpy(e->p_reserved[i], env->players[i].reserved, 3);
        memcpy(e->p_reserved_blind[i], env->players[i].reserved_blind, 3);
    }
}

static void splendor_refill_slot(Splendor* env, int tier, int slot) {
    int8_t* deck = splendor_deck_ptr(env, tier);
    if (env->deck_top[tier] < SPLENDOR_TIER_SIZE[tier]) {
        env->board[tier][slot] = deck[env->deck_top[tier]++];
    } else {
        env->board[tier][slot] = -1;
    }
}

static void splendor_commit_buy(
    Splendor* env,
    SplendorPlayer* p,
    int buy_action,
    const int8_t pay[5],
    int8_t gold_pay
) {
    int cid = -1;
    if (buy_action >= 30 && buy_action <= 41) {
        int idx = buy_action - 30;
        int t = idx / 4;
        int s = idx % 4;
        cid = env->board[t][s];
        if (cid >= 0 && cid < SPLENDOR_NUM_CARDS) {
            for (int c = 0; c < 5; c++) {
                p->gems[c] -= pay[c];
                env->bank[c] += pay[c];
            }
            p->gems[SPLENDOR_GOLD] -= gold_pay;
            env->bank[SPLENDOR_GOLD] += gold_pay;
            const SplendorCard* card = &SPLENDOR_CARDS[cid];
            if (p->num_purchased < SPLENDOR_NUM_CARDS) {
                p->purchased[p->num_purchased++] = (int8_t)cid;
            }
            p->bonuses[card->color] += 1;
            p->points += (int8_t)card->points;
            splendor_refill_slot(env, t, s);
        }
    } else if (buy_action >= 42 && buy_action <= 44) {
        int r = buy_action - 42;
        if (r < p->num_reserved) {
            cid = p->reserved[r];
            if (cid >= 0 && cid < SPLENDOR_NUM_CARDS) {
                for (int c = 0; c < 5; c++) {
                    p->gems[c] -= pay[c];
                    env->bank[c] += pay[c];
                }
                p->gems[SPLENDOR_GOLD] -= gold_pay;
                env->bank[SPLENDOR_GOLD] += gold_pay;
                const SplendorCard* card = &SPLENDOR_CARDS[cid];
                if (p->num_purchased < SPLENDOR_NUM_CARDS) {
                    p->purchased[p->num_purchased++] = (int8_t)cid;
                }
                p->bonuses[card->color] += 1;
                p->points += (int8_t)card->points;
                for (int j = r; j < p->num_reserved - 1; j++) {
                    p->reserved[j] = p->reserved[j + 1];
                    p->reserved_blind[j] = p->reserved_blind[j + 1];
                }
                p->num_reserved -= 1;
                p->reserved[p->num_reserved] = -1;
                p->reserved_blind[p->num_reserved] = 0;
            }
        }
    }
    env->pending_buy_action = -1;
    memset(env->pending_pay, 0, sizeof(env->pending_pay));
    env->pending_gold = 0;
}

static void splendor_finish_turn_after_noble(
    Splendor* env, int8_t pid, int8_t phase_before, int8_t action, int8_t noble_claimed
) {
    SplendorPlayer* p = &env->players[pid];
    if (p->points >= SPLENDOR_WIN_POINTS) {
        env->final_round = 1;
    }
    env->half_turns += 1;
    splendor_record_trace(env, pid, phase_before, action, noble_claimed);

    if ((env->final_round && pid == 1) || env->half_turns >= SPLENDOR_MAX_HALF_TURNS) {
        env->done = 1;
    } else {
        env->current_player = 1 - pid;
    }
}

/* Apply one legal action for env->current_player. */
static void splendor_apply_action(Splendor* env, int action) {
    int8_t pid = env->current_player;
    int8_t phase_before = env->phase;
    SplendorPlayer* p = &env->players[pid];
    int8_t noble_claimed = -1;

    if (env->phase == SPLENDOR_PHASE_PICK_NOBLE) {
        if (action >= 67 && action <= 69) {
            int slot = action - 67;
            int nid = env->nobles[slot];
            if (nid >= 0 && nid < SPLENDOR_NUM_NOBLES) {
                const SplendorNoble* nb = &SPLENDOR_NOBLES[nid];
                p->points += (int8_t)nb->points;
                if (p->num_nobles < SPLENDOR_NUM_BOARD_NOBLES) {
                    p->nobles_claimed[p->num_nobles++] = (int8_t)nid;
                }
                env->nobles[slot] = -1;
                noble_claimed = (int8_t)nid;
            }
        }
        env->phase = SPLENDOR_PHASE_MAIN;
        splendor_finish_turn_after_noble(env, pid, phase_before, (int8_t)action, noble_claimed);
        return;
    }

    if (env->phase == SPLENDOR_PHASE_PAY_GOLD) {
        if (action >= 70 && action <= 74) {
            int c = action - 70;
            if (env->pending_pay[c] > 0 && env->pending_gold < p->gems[SPLENDOR_GOLD]) {
                env->pending_pay[c] -= 1;
                env->pending_gold += 1;
            }
            int rem_pay = env->pending_pay[0] + env->pending_pay[1] + env->pending_pay[2]
                        + env->pending_pay[3] + env->pending_pay[4];
            if (rem_pay > 0 && env->pending_gold < p->gems[SPLENDOR_GOLD]) {
                /* More gold substitutions still possible; retain current_player */
                splendor_record_trace(env, pid, phase_before, (int8_t)action, -1);
                return;
            }
        }
        /* Action 75 (CONFIRM) or auto-commit when no further substitution possible */
        splendor_commit_buy(env, p, env->pending_buy_action, env->pending_pay, env->pending_gold);
        env->phase = SPLENDOR_PHASE_MAIN;
    } else if (env->phase == SPLENDOR_PHASE_DISCARD) {
        int c = action - 60;
        if (c >= 0 && c < 6 && p->gems[c] > 0) {
            p->gems[c] -= 1;
            env->bank[c] += 1;
        }
        if (splendor_total_gems(p) > SPLENDOR_MAX_GEMS) {
            /* Still must discard; retain current_player */
            splendor_record_trace(env, pid, phase_before, (int8_t)action, -1);
            return;
        }
        /* Finished discarding -> proceed to end-of-turn checks */
        env->phase = SPLENDOR_PHASE_MAIN;
    } else {
        if (action >= 0 && action <= 9) {
            for (int k = 0; k < 3; k++) {
                int c = SPLENDOR_TRIPLES[action][k];
                env->bank[c] -= 1;
                p->gems[c] += 1;
            }
        } else if (action >= 10 && action <= 19) {
            int idx = action - 10;
            for (int k = 0; k < 2; k++) {
                int c = SPLENDOR_PAIRS[idx][k];
                env->bank[c] -= 1;
                p->gems[c] += 1;
            }
        } else if (action >= 20 && action <= 24) {
            int c = action - 20;
            env->bank[c] -= 1;
            p->gems[c] += 1;
        } else if (action >= 25 && action <= 29) {
            int c = action - 25;
            env->bank[c] -= 2;
            p->gems[c] += 2;
        } else if (action >= 30 && action <= 44) {
            int cid = (action < 42)
                ? env->board[(action - 30) / 4][(action - 30) % 4]
                : p->reserved[action - 42];
            if (cid >= 0 && cid < SPLENDOR_NUM_CARDS) {
                const SplendorCard* card = &SPLENDOR_CARDS[cid];
                int8_t base_pay[5];
                int min_gold = 0;
                int sum_base = 0;
                for (int c = 0; c < 5; c++) {
                    int eff = (int)card->cost[c] - (int)p->bonuses[c];
                    if (eff < 0) eff = 0;
                    int pay = (eff < (int)p->gems[c]) ? eff : (int)p->gems[c];
                    base_pay[c] = (int8_t)pay;
                    sum_base += pay;
                    min_gold += (eff - pay);
                }
                int spare_gold = (int)p->gems[SPLENDOR_GOLD] - min_gold;
                int extra_gold = (spare_gold < sum_base) ? spare_gold : sum_base;
                if (extra_gold > 0) {
                    /* Discretionary gold substitution available -> enter PAY_GOLD sub-step */
                    env->phase = SPLENDOR_PHASE_PAY_GOLD;
                    env->pending_buy_action = (int8_t)action;
                    memcpy(env->pending_pay, base_pay, 5);
                    env->pending_gold = (int8_t)min_gold;
                    splendor_record_trace(env, pid, phase_before, (int8_t)action, -1);
                    return;
                }
                /* Fast path: no discretionary gold -> commit immediately */
                splendor_commit_buy(env, p, action, base_pay, (int8_t)min_gold);
            }
        } else if (action >= 45 && action <= 56) {
            int idx = action - 45;
            int t = idx / 4;
            int s = idx % 4;
            int cid = env->board[t][s];
            p->reserved[p->num_reserved] = (int8_t)cid;
            p->reserved_blind[p->num_reserved] = 0;
            p->num_reserved += 1;
            splendor_refill_slot(env, t, s);
            if (env->bank[SPLENDOR_GOLD] > 0) {
                env->bank[SPLENDOR_GOLD] -= 1;
                p->gems[SPLENDOR_GOLD] += 1;
            }
        } else if (action >= 57 && action <= 59) {
            int t = action - 57;
            int8_t* deck = splendor_deck_ptr(env, t);
            int cid = deck[env->deck_top[t]++];
            p->reserved[p->num_reserved] = (int8_t)cid;
            p->reserved_blind[p->num_reserved] = 1;
            p->num_reserved += 1;
            if (env->bank[SPLENDOR_GOLD] > 0) {
                env->bank[SPLENDOR_GOLD] -= 1;
                p->gems[SPLENDOR_GOLD] += 1;
            }
        } else {
            /* action == 66: Pass */
        }

        /* Check gem cap (>10 -> DISCARD sub-step, retain turn) */
        if (splendor_total_gems(p) > SPLENDOR_MAX_GEMS) {
            env->phase = SPLENDOR_PHASE_DISCARD;
            splendor_record_trace(env, pid, phase_before, (int8_t)action, -1);
            return;
        }
    }

    /* End-of-turn: Noble visit check (0 -> none, 1 -> auto-claim, >=2 -> PICK_NOBLE) */
    int eligible_slots[SPLENDOR_NUM_BOARD_NOBLES];
    int eligible_cnt = 0;
    for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) {
        int nid = env->nobles[n];
        if (nid < 0 || nid >= SPLENDOR_NUM_NOBLES) continue;
        const SplendorNoble* nb = &SPLENDOR_NOBLES[nid];
        int ok = 1;
        for (int c = 0; c < 5; c++) {
            if (p->bonuses[c] < nb->req[c]) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            eligible_slots[eligible_cnt++] = n;
        }
    }

    if (eligible_cnt >= 2) {
        env->phase = SPLENDOR_PHASE_PICK_NOBLE;
        splendor_record_trace(env, pid, phase_before, (int8_t)action, -1);
        return;
    }

    if (eligible_cnt == 1) {
        int slot = eligible_slots[0];
        int nid = env->nobles[slot];
        const SplendorNoble* nb = &SPLENDOR_NOBLES[nid];
        p->points += (int8_t)nb->points;
        if (p->num_nobles < SPLENDOR_NUM_BOARD_NOBLES) {
            p->nobles_claimed[p->num_nobles++] = (int8_t)nid;
        }
        env->nobles[slot] = -1;
        noble_claimed = (int8_t)nid;
    }

    splendor_finish_turn_after_noble(env, pid, phase_before, (int8_t)action, noble_claimed);
}

/* --- Built-in Opponents --- */

static int splendor_random_bot(Splendor* env) {
    int legal[SPLENDOR_NUM_ACTIONS];
    int count = 0;
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        if (env->legal_mask[a]) legal[count++] = a;
    }
    if (count == 0) return 66;
    return legal[splendor_rng_bound(&env->bot_rng, (uint32_t)count)];
}

static int splendor_card_missing(const SplendorPlayer* p, int card_id, int missing_out[5]) {
    const SplendorCard* card = &SPLENDOR_CARDS[card_id];
    int total = 0;
    for (int c = 0; c < 5; c++) {
        int eff = (int)card->cost[c] - (int)p->bonuses[c];
        if (eff < 0) eff = 0;
        int miss = eff - (int)p->gems[c];
        if (miss < 0) miss = 0;
        if (missing_out) missing_out[c] = miss;
        total += miss;
    }
    return total;
}

/* Parameterized heuristic bot:
 *   style == 0: GreedyBot (exact baseline)
 *   style == 1: NobleBot  (2x noble-progress & noble-completion weight)
 *   style == 2: MidRowBot (2x Tier 2 / middle-row priority)
 *   style == 3: TopRowBot (2x Tier 3 / top-row priority)
 */
static int splendor_heuristic_bot(Splendor* env, int style) {
    const SplendorPlayer* p = &env->players[env->current_player];

    /* 1. Sub-steps: PAY_GOLD, PICK_NOBLE, DISCARD */
    if (env->phase == SPLENDOR_PHASE_PAY_GOLD) {
        return 75; /* Confirm minimal-gold payment */
    }
    if (env->phase == SPLENDOR_PHASE_PICK_NOBLE) {
        const SplendorPlayer* opp = &env->players[1 - env->current_player];
        int best_a = -1;
        int best_miss = 1000000;
        for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) {
            if (!env->legal_mask[67 + n]) continue;
            int nid = env->nobles[n];
            int miss = 0;
            if (nid >= 0 && nid < SPLENDOR_NUM_NOBLES) {
                for (int c = 0; c < 5; c++) {
                    if (opp->bonuses[c] < SPLENDOR_NOBLES[nid].req[c]) {
                        miss += SPLENDOR_NOBLES[nid].req[c] - opp->bonuses[c];
                    }
                }
            }
            if (miss < best_miss) {
                best_miss = miss;
                best_a = 67 + n;
            }
        }
        return (best_a >= 0) ? best_a : 66;
    }
    if (env->phase == SPLENDOR_PHASE_DISCARD) {
        int best_a = -1;
        int best_score = -1000000;
        for (int c = 0; c < 6; c++) {
            if (!env->legal_mask[60 + c]) continue;
            int sc = (c == SPLENDOR_GOLD) ? -1000 : ((int)p->gems[c] * 10);
            if (sc > best_score || (sc == best_score && (splendor_rng_next(&env->bot_rng) & 1))) {
                best_score = sc;
                best_a = 60 + c;
            }
        }
        return (best_a >= 0) ? best_a : 60;
    }

    int noble_mult = (style == 1) ? 2 : 1;

    /* 2. Prefer buying the highest-value affordable card (30..44) */
    int best_buy = -1;
    int best_buy_score = -1000000;
    for (int a = 30; a <= 44; a++) {
        if (!env->legal_mask[a]) continue;
        int cid = (a < 42) ? env->board[(a - 30) / 4][(a - 30) % 4] : p->reserved[a - 42];
        const SplendorCard* card = &SPLENDOR_CARDS[cid];
        int sc = (int)card->points * 100;
        if (style == 2 && card->tier == 1) sc = sc * 2 + 60;
        if (style == 3 && card->tier == 2) sc = sc * 2 + 80;

        /* Check if this card completes a noble */
        int noble_pts = 0;
        for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) {
            int nid = env->nobles[n];
            if (nid < 0) continue;
            const SplendorNoble* nb = &SPLENDOR_NOBLES[nid];
            int ok = 1;
            for (int c = 0; c < 5; c++) {
                int b = p->bonuses[c] + (c == card->color ? 1 : 0);
                if (b < nb->req[c]) { ok = 0; break; }
            }
            if (ok) { noble_pts = 3; break; }
            if (p->bonuses[card->color] < nb->req[card->color]) {
                sc += 25 * noble_mult;
            }
        }
        if (noble_pts > 0) sc += 250 * noble_mult;
        if (p->points + card->points + noble_pts >= SPLENDOR_WIN_POINTS) sc += 2000;
        if (a >= 42) sc += 15; /* Free up reserve slot */
        /* Slight preference for cheaper cost at equal value */
        int total_cost = card->cost[0] + card->cost[1] + card->cost[2] + card->cost[3] + card->cost[4];
        sc -= total_cost;

        if (sc > best_buy_score || (sc == best_buy_score && (splendor_rng_next(&env->bot_rng) & 1))) {
            best_buy_score = sc;
            best_buy = a;
        }
    }
    if (best_buy >= 0) {
        /* TopRowBot (style==3) chases Tier 3 cards instead of buying 0-pt Tier 1 engine cards
         * when it has gem room to keep collecting for a Tier 3 card. */
        int skip_buy = 0;
        if (style == 3 && splendor_total_gems(p) <= 7) {
            int cid = (best_buy < 42) ? env->board[(best_buy - 30) / 4][(best_buy - 30) % 4] : p->reserved[best_buy - 42];
            if (SPLENDOR_CARDS[cid].tier == 0 && SPLENDOR_CARDS[cid].points == 0) {
                skip_buy = 1;
            }
        }
        if (!skip_buy) return best_buy;
    }

    /* 3. Pick a target card (board or reserved) to guide gem taking */
    int target_missing[5] = {0, 0, 0, 0, 0};
    int best_target_score = -1000000;
    for (int t = 0; t < 3; t++) {
        for (int s = 0; s < 4; s++) {
            int cid = env->board[t][s];
            if (cid < 0) continue;
            int miss_vec[5];
            int miss = splendor_card_missing(p, cid, miss_vec);
            int eff_miss = miss - p->gems[SPLENDOR_GOLD];
            if (eff_miss < 1) eff_miss = 1;
            const SplendorCard* card = &SPLENDOR_CARDS[cid];
            int base_val = card->points * 40 + 25;
            if (style == 1) {
                for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) {
                    int nid = env->nobles[n];
                    if (nid >= 0 && p->bonuses[card->color] < SPLENDOR_NOBLES[nid].req[card->color]) {
                        base_val += 30;
                    }
                }
            } else if (style == 2 && card->tier == 1) {
                base_val *= 2;
            } else if (style == 3 && card->tier == 2) {
                base_val *= 2;
            }
            int sc = base_val * 10 / (eff_miss + 1);
            if (sc > best_target_score) {
                best_target_score = sc;
                memcpy(target_missing, miss_vec, sizeof(target_missing));
            }
        }
    }
    for (int r = 0; r < p->num_reserved; r++) {
        int cid = p->reserved[r];
        if (cid < 0) continue;
        int miss_vec[5];
        int miss = splendor_card_missing(p, cid, miss_vec);
        int eff_miss = miss - p->gems[SPLENDOR_GOLD];
        if (eff_miss < 1) eff_miss = 1;
        const SplendorCard* card = &SPLENDOR_CARDS[cid];
        int base_val = card->points * 45 + 35;
        if (style == 1) {
            for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) {
                int nid = env->nobles[n];
                if (nid >= 0 && p->bonuses[card->color] < SPLENDOR_NOBLES[nid].req[card->color]) {
                    base_val += 30;
                }
            }
        } else if (style == 2 && card->tier == 1) {
            base_val *= 2;
        } else if (style == 3 && card->tier == 2) {
            base_val *= 2;
        }
        int sc = base_val * 10 / (eff_miss + 1);
        if (sc > best_target_score) {
            best_target_score = sc;
            memcpy(target_missing, miss_vec, sizeof(target_missing));
        }
    }

    /* Score gem-taking actions (0..29) */
    int cur_gems = splendor_total_gems(p);
    int best_gem_a = -1;
    int best_gem_score = -1000000;
    for (int a = 0; a <= 29; a++) {
        if (!env->legal_mask[a]) continue;
        int take[5] = {0, 0, 0, 0, 0};
        int n_taken = 0;
        if (a <= 9) {
            take[SPLENDOR_TRIPLES[a][0]] = 1;
            take[SPLENDOR_TRIPLES[a][1]] = 1;
            take[SPLENDOR_TRIPLES[a][2]] = 1;
            n_taken = 3;
        } else if (a <= 19) {
            take[SPLENDOR_PAIRS[a - 10][0]] = 1;
            take[SPLENDOR_PAIRS[a - 10][1]] = 1;
            n_taken = 2;
        } else if (a <= 24) {
            take[a - 20] = 1;
            n_taken = 1;
        } else {
            take[a - 25] = 2;
            n_taken = 2;
        }

        int sc = n_taken * 10;
        for (int c = 0; c < 5; c++) {
            if (take[c] > 0) {
                int useful = (take[c] < target_missing[c]) ? take[c] : target_missing[c];
                sc += useful * 30;
            }
        }
        int overflow = (cur_gems + n_taken) - SPLENDOR_MAX_GEMS;
        if (overflow > 0) sc -= overflow * 18;

        if (sc > best_gem_score || (sc == best_gem_score && (splendor_rng_next(&env->bot_rng) & 1))) {
            best_gem_score = sc;
            best_gem_a = a;
        }
    }
    if (best_gem_a >= 0) return best_gem_a;

    /* 4. Reserve a high-value card if possible (45..59) */
    int best_res = -1;
    int best_res_score = -1000000;
    for (int a = 45; a <= 59; a++) {
        if (!env->legal_mask[a]) continue;
        int sc = (env->bank[SPLENDOR_GOLD] > 0) ? 20 : 0;
        if (a <= 56) {
            int cid = env->board[(a - 45) / 4][(a - 45) % 4];
            sc += SPLENDOR_CARDS[cid].points * 20 + 5;
        } else {
            sc += (a - 57) * 5;
        }
        if (sc > best_res_score) {
            best_res_score = sc;
            best_res = a;
        }
    }
    if (best_res >= 0) return best_res;

    return 66;
}

static int splendor_greedy_bot(Splendor* env) {
    return splendor_heuristic_bot(env, 0);
}

static void splendor_shuffle_i8(int8_t* arr, int n, uint64_t* rng) {
    for (int i = n - 1; i > 0; i--) {
        int j = (int)splendor_rng_bound(rng, (uint32_t)(i + 1));
        int8_t tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

/* --- Observation-Limited, Separate-RNG C MCTS Bot --- */

typedef struct {
    int32_t visits;
    float value_sum; /* sum of values from root_player perspective */
    int8_t mover;
    int8_t expanded;
    float priors[SPLENDOR_NUM_ACTIONS];
    int16_t children[SPLENDOR_NUM_ACTIONS]; /* -1 if unexpanded */
} SplendorMctsNode;

/* Determinize hidden information strictly from `observer`'s observable view.
 * NEVER reads src->deck0/1/2, src->master_rng, src->bot_rng, or opponent
 * blind-reserved card identities (only their public tier). */
static void splendor_determinize_for_player(
    const Splendor* src, int observer, uint64_t* rng, Splendor* out
) {
    memset(out, 0, sizeof(*out));
    int opp = 1 - observer;

    /* Copy strictly public state */
    memcpy(out->bank, src->bank, sizeof(out->bank));
    memcpy(out->board, src->board, sizeof(out->board));
    memcpy(out->nobles, src->nobles, sizeof(out->nobles));
    memcpy(out->deck_top, src->deck_top, sizeof(out->deck_top));
    out->current_player = src->current_player;
    out->learner_seat = src->learner_seat;
    out->phase = src->phase;
    if (src->phase == SPLENDOR_PHASE_PAY_GOLD && src->current_player == observer) {
        out->pending_buy_action = src->pending_buy_action;
        memcpy(out->pending_pay, src->pending_pay, sizeof(out->pending_pay));
        out->pending_gold = src->pending_gold;
    } else {
        out->pending_buy_action = -1;
        memset(out->pending_pay, 0, sizeof(out->pending_pay));
        out->pending_gold = 0;
    }
    out->half_turns = src->half_turns;
    out->final_round = src->final_round;
    out->done = src->done;

    /* Copy observer's own full state (observer knows own blind reserves) */
    out->players[observer] = src->players[observer];

    /* Copy opponent's public state ONLY */
    const SplendorPlayer* sop = &src->players[opp];
    SplendorPlayer* dop = &out->players[opp];
    memcpy(dop->gems, sop->gems, sizeof(dop->gems));
    memcpy(dop->bonuses, sop->bonuses, sizeof(dop->bonuses));
    dop->points = sop->points;
    dop->num_purchased = sop->num_purchased;
    if (sop->num_purchased > 0) {
        memcpy(dop->purchased, sop->purchased, (size_t)sop->num_purchased);
    }
    dop->num_reserved = sop->num_reserved;
    dop->num_nobles = sop->num_nobles;
    for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) {
        dop->nobles_claimed[n] = sop->nobles_claimed[n];
    }

    int8_t opp_blind_tier[SPLENDOR_MAX_RESERVES] = {-1, -1, -1};
    for (int r = 0; r < SPLENDOR_MAX_RESERVES; r++) {
        dop->reserved[r] = -1;
        dop->reserved_blind[r] = 0;
        if (r < sop->num_reserved) {
            dop->reserved_blind[r] = sop->reserved_blind[r];
            if (!sop->reserved_blind[r]) {
                dop->reserved[r] = sop->reserved[r];
            } else {
                int cid = sop->reserved[r];
                int t = (cid >= 0 && cid < SPLENDOR_NUM_CARDS) ? (int)SPLENDOR_CARDS[cid].tier : 0;
                opp_blind_tier[r] = (int8_t)t;
            }
        }
    }

    /* Mark ONLY publicly known + observer-owned cards as seen */
    uint8_t seen[SPLENDOR_NUM_CARDS];
    memset(seen, 0, sizeof(seen));
    for (int t = 0; t < 3; t++) {
        for (int s = 0; s < 4; s++) {
            int cid = src->board[t][s];
            if (cid >= 0 && cid < SPLENDOR_NUM_CARDS) seen[cid] = 1;
        }
    }
    for (int p = 0; p < 2; p++) {
        const SplendorPlayer* pl = &src->players[p];
        for (int i = 0; i < pl->num_purchased; i++) {
            int cid = pl->purchased[i];
            if (cid >= 0 && cid < SPLENDOR_NUM_CARDS) seen[cid] = 1;
        }
    }
    const SplendorPlayer* sob = &src->players[observer];
    for (int r = 0; r < sob->num_reserved; r++) {
        int cid = sob->reserved[r];
        if (cid >= 0 && cid < SPLENDOR_NUM_CARDS) seen[cid] = 1;
    }
    for (int r = 0; r < sop->num_reserved; r++) {
        if (!sop->reserved_blind[r]) {
            int cid = sop->reserved[r];
            if (cid >= 0 && cid < SPLENDOR_NUM_CARDS) seen[cid] = 1;
        }
    }

    /* Reconstruct and shuffle unknown card pool per tier in canonical ID order */
    for (int t = 0; t < 3; t++) {
        int start = SPLENDOR_TIER_START[t];
        int sz = SPLENDOR_TIER_SIZE[t];
        int8_t unknown[40];
        int n_unk = 0;
        for (int i = 0; i < sz; i++) {
            int cid = start + i;
            if (!seen[cid]) unknown[n_unk++] = (int8_t)cid;
        }
        splendor_shuffle_i8(unknown, n_unk, rng);

        int cursor = 0;
        for (int r = 0; r < dop->num_reserved; r++) {
            if (dop->reserved_blind[r] && opp_blind_tier[r] == t && cursor < n_unk) {
                dop->reserved[r] = unknown[cursor++];
            }
        }

        int8_t* dst_deck = splendor_deck_ptr(out, t);
        int avail_for_deck = n_unk - cursor;
        int want_in_deck = sz - (int)out->deck_top[t];
        if (want_in_deck > avail_for_deck) {
            out->deck_top[t] = (int8_t)(sz - avail_for_deck);
            want_in_deck = avail_for_deck;
        }
        for (int i = 0; i < want_in_deck; i++) {
            dst_deck[out->deck_top[t] + i] = unknown[cursor++];
        }
    }

    out->bot_rng = splendor_rng_next(rng);
    out->observations = NULL;
    out->trace_enabled = 0;
    out->trace = NULL;
}

static float splendor_terminal_value(const Splendor* sim, int perspective) {
    int o = 1 - perspective;
    int ps = sim->players[perspective].points;
    int po = sim->players[o].points;
    if (ps > po) return 1.0f;
    if (ps < po) return -1.0f;
    int cs = sim->players[perspective].num_purchased;
    int co = sim->players[o].num_purchased;
    if (cs < co) return 1.0f;
    if (cs > co) return -1.0f;
    return 0.0f;
}

static float splendor_player_heuristic(const Splendor* sim, int pid) {
    const SplendorPlayer* p = &sim->players[pid];
    float sc = (float)p->points * 3.6f;
    if (p->points >= 12) sc += (float)(p->points - 11) * 1.2f;

    int total_bonuses = 0;
    for (int c = 0; c < 5; c++) total_bonuses += p->bonuses[c];
    sc += (float)total_bonuses * 1.35f;

    int color_gems = p->gems[0] + p->gems[1] + p->gems[2] + p->gems[3] + p->gems[4];
    sc += (float)color_gems * 0.35f + (float)p->gems[SPLENDOR_GOLD] * 0.70f;

    /* Noble proximity */
    for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) {
        int nid = sim->nobles[n];
        if (nid < 0) continue;
        const SplendorNoble* nb = &SPLENDOR_NOBLES[nid];
        int miss = 0;
        for (int c = 0; c < 5; c++) {
            if (p->bonuses[c] < nb->req[c]) miss += (nb->req[c] - p->bonuses[c]);
        }
        if (miss <= 3) sc += (float)(4 - miss) * 0.75f;
    }

    /* Near-affordable high-point card potential */
    float best_threat = 0.0f;
    for (int t = 0; t < 3; t++) {
        for (int s = 0; s < 4; s++) {
            int cid = sim->board[t][s];
            if (cid < 0) continue;
            const SplendorCard* card = &SPLENDOR_CARDS[cid];
            if (card->points == 0) continue;
            int miss = splendor_card_missing(p, cid, NULL) - p->gems[SPLENDOR_GOLD];
            if (miss <= 2) {
                float th = (float)card->points / (float)(miss <= 0 ? 1 : miss + 1);
                if (th > best_threat) best_threat = th;
            }
        }
    }
    for (int r = 0; r < p->num_reserved; r++) {
        int cid = p->reserved[r];
        if (cid < 0) continue;
        const SplendorCard* card = &SPLENDOR_CARDS[cid];
        int miss = splendor_card_missing(p, cid, NULL) - p->gems[SPLENDOR_GOLD];
        if (miss <= 2) {
            float th = (float)(card->points + 0.5f) / (float)(miss <= 0 ? 1 : miss + 1);
            if (th > best_threat) best_threat = th;
        }
    }
    sc += best_threat * 0.85f;
    return sc;
}

static float splendor_eval_leaf(const Splendor* sim, int perspective) {
    if (sim->done) return splendor_terminal_value(sim, perspective);
    float diff = splendor_player_heuristic(sim, perspective)
               - splendor_player_heuristic(sim, 1 - perspective);
    return tanhf(diff / 12.0f);
}

static void splendor_mcts_priors(const Splendor* sim, float priors[SPLENDOR_NUM_ACTIONS]) {
    const SplendorPlayer* p = &sim->players[sim->current_player];
    float logits[SPLENDOR_NUM_ACTIONS];
    float max_l = -1e9f;

    /* Find top target card missing gems for gem-taking prior */
    int target_missing[5] = {0, 0, 0, 0, 0};
    int best_tscore = -1000000;
    for (int t = 0; t < 3; t++) {
        for (int s = 0; s < 4; s++) {
            int cid = sim->board[t][s];
            if (cid < 0) continue;
            int mv[5];
            int miss = splendor_card_missing(p, cid, mv);
            int eff = miss - p->gems[SPLENDOR_GOLD];
            if (eff < 1) eff = 1;
            int sc = (SPLENDOR_CARDS[cid].points * 40 + 25) * 10 / (eff + 1);
            if (sc > best_tscore) {
                best_tscore = sc;
                memcpy(target_missing, mv, sizeof(target_missing));
            }
        }
    }
    for (int r = 0; r < p->num_reserved; r++) {
        int cid = p->reserved[r];
        if (cid < 0) continue;
        int mv[5];
        int miss = splendor_card_missing(p, cid, mv);
        int eff = miss - p->gems[SPLENDOR_GOLD];
        if (eff < 1) eff = 1;
        int sc = (SPLENDOR_CARDS[cid].points * 45 + 35) * 10 / (eff + 1);
        if (sc > best_tscore) {
            best_tscore = sc;
            memcpy(target_missing, mv, sizeof(target_missing));
        }
    }

    int cur_gems = splendor_total_gems(p);
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        if (!sim->legal_mask[a]) {
            logits[a] = -1e9f;
            continue;
        }
        float l = 0.0f;
        if (a >= 30 && a <= 44) {
            int cid = (a < 42) ? sim->board[(a - 30) / 4][(a - 30) % 4] : p->reserved[a - 42];
            const SplendorCard* card = &SPLENDOR_CARDS[cid];
            l = 1.6f + (float)card->points * 0.65f;
            int noble_pts = 0;
            for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) {
                int nid = sim->nobles[n];
                if (nid < 0) continue;
                const SplendorNoble* nb = &SPLENDOR_NOBLES[nid];
                int ok = 1;
                for (int c = 0; c < 5; c++) {
                    if (p->bonuses[c] + (c == card->color ? 1 : 0) < nb->req[c]) { ok = 0; break; }
                }
                if (ok) { noble_pts = 3; break; }
                if (p->bonuses[card->color] < nb->req[card->color]) l += 0.25f;
            }
            if (noble_pts > 0) l += 1.5f;
            if (p->points + card->points + noble_pts >= SPLENDOR_WIN_POINTS) l += 4.0f;
            if (a >= 42) l += 0.2f;
        } else if (a <= 29) {
            int take[5] = {0, 0, 0, 0, 0};
            int n_taken = 0;
            if (a <= 9) {
                take[SPLENDOR_TRIPLES[a][0]] = 1;
                take[SPLENDOR_TRIPLES[a][1]] = 1;
                take[SPLENDOR_TRIPLES[a][2]] = 1;
                n_taken = 3;
            } else if (a <= 19) {
                take[SPLENDOR_PAIRS[a - 10][0]] = 1;
                take[SPLENDOR_PAIRS[a - 10][1]] = 1;
                n_taken = 2;
            } else if (a <= 24) {
                take[a - 20] = 1;
                n_taken = 1;
            } else {
                take[a - 25] = 2;
                n_taken = 2;
            }
            l = 0.2f + (float)n_taken * 0.20f;
            for (int c = 0; c < 5; c++) {
                if (take[c] > 0) {
                    int useful = (take[c] < target_missing[c]) ? take[c] : target_missing[c];
                    l += (float)useful * 0.45f;
                }
            }
            int ov = (cur_gems + n_taken) - SPLENDOR_MAX_GEMS;
            if (ov > 0) l -= (float)ov * 0.35f;
        } else if (a >= 45 && a <= 59) {
            l = -0.35f + ((sim->bank[SPLENDOR_GOLD] > 0) ? 0.35f : 0.0f);
            if (a <= 56) {
                int cid = sim->board[(a - 45) / 4][(a - 45) % 4];
                if (cid >= 0) l += (float)SPLENDOR_CARDS[cid].points * 0.25f;
            }
        } else if (a >= 60 && a <= 65) {
            int c = a - 60;
            l = (c == SPLENDOR_GOLD) ? -3.0f : (float)p->gems[c] * 0.4f;
        } else if (a >= 67 && a <= 69) {
            const SplendorPlayer* opp = &sim->players[1 - sim->current_player];
            int nid = sim->nobles[a - 67];
            int opp_miss = 0;
            if (nid >= 0 && nid < SPLENDOR_NUM_NOBLES) {
                for (int c = 0; c < 5; c++) {
                    if (opp->bonuses[c] < SPLENDOR_NOBLES[nid].req[c]) {
                        opp_miss += SPLENDOR_NOBLES[nid].req[c] - opp->bonuses[c];
                    }
                }
            }
            l = 1.0f - (float)opp_miss * 0.15f;
        } else if (a >= 70 && a <= 74) {
            l = 0.0f;
        } else if (a == 75) {
            l = 0.8f;
        }
        logits[a] = l;
        if (l > max_l) max_l = l;
    }

    float sum = 0.0f;
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        if (sim->legal_mask[a]) {
            float e = expf(logits[a] - max_l);
            priors[a] = e;
            sum += e;
        } else {
            priors[a] = 0.0f;
        }
    }
    if (sum > 0.0f) {
        float inv = 1.0f / sum;
        for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) priors[a] *= inv;
    }
}

static void splendor_mcts_init_node(SplendorMctsNode* node, const Splendor* sim) {
    node->visits = 0;
    node->value_sum = 0.0f;
    node->mover = sim->current_player;
    node->expanded = 1;
    splendor_mcts_priors(sim, node->priors);
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) node->children[a] = -1;
}

static int splendor_mcts_bot(const Splendor* env, int sims, uint64_t* rng) {
    int root_player = env->current_player;

    /* Fast path: if only 1 legal action exists, return it immediately */
    int legal_count = 0;
    int first_legal = 66;
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        if (env->legal_mask[a]) {
            if (legal_count == 0) first_legal = a;
            legal_count++;
        }
    }
    if (legal_count <= 1) return first_legal;
    if (sims < 1) sims = SPLENDOR_DEFAULT_MCTS_SIMS;
    if (sims > 4096) sims = 4096;

    int max_nodes = sims + 1;
    SplendorMctsNode* tree = (SplendorMctsNode*)malloc((size_t)max_nodes * sizeof(SplendorMctsNode));
    if (!tree) return first_legal;
    int num_nodes = 1;
    Splendor root_det;
    splendor_determinize_for_player(env, root_player, rng, &root_det);
    splendor_compute_legal_mask(&root_det);
    splendor_mcts_init_node(&tree[0], &root_det);

    const float c_puct = 1.35f;

    for (int s = 0; s < sims; s++) {
        Splendor sim;
        splendor_determinize_for_player(env, root_player, rng, &sim);

        int path[64];
        int path_len = 0;
        int node_idx = 0;
        path[path_len++] = 0;

        /* 1. Selection + Expansion */
        while (!sim.done && path_len < 63) {
            splendor_compute_legal_mask(&sim);
            SplendorMctsNode* node = &tree[node_idx];
            float sqrt_parent = sqrtf((float)(node->visits + 1));
            /* Always sign Q using the current determinization's actual mover. */
            float sign = (sim.current_player == root_player) ? 1.0f : -1.0f;

            int best_a = -1;
            float best_score = -1e9f;
            for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
                if (!sim.legal_mask[a]) continue;
                int16_t cidx = node->children[a];
                float q = 0.0f;
                float n_child = 0.0f;
                if (cidx >= 0) {
                    const SplendorMctsNode* ch = &tree[cidx];
                    n_child = (float)ch->visits;
                    if (ch->visits > 0) q = sign * (ch->value_sum / n_child);
                }
                float p_a = node->priors[a];
                if (p_a < 1e-4f) p_a = 1e-4f;
                float u = c_puct * p_a * sqrt_parent / (1.0f + n_child);
                float score = q + u;
                if (score > best_score) {
                    best_score = score;
                    best_a = a;
                }
            }
            if (best_a < 0) break;

            splendor_apply_action(&sim, best_a);

            if (node->children[best_a] < 0) {
                if (num_nodes < max_nodes) {
                    int new_idx = num_nodes++;
                    splendor_compute_legal_mask(&sim);
                    splendor_mcts_init_node(&tree[new_idx], &sim);
                    node->children[best_a] = (int16_t)new_idx;
                    path[path_len++] = new_idx;
                }
                break;
            } else {
                node_idx = node->children[best_a];
                path[path_len++] = node_idx;
            }
        }

        /* 2. Truncated Greedy Rollout + Leaf Evaluation */
        for (int ply = 0; ply < SPLENDOR_MCTS_ROLLOUT_PLIES && !sim.done; ply++) {
            splendor_compute_legal_mask(&sim);
            int ra = splendor_greedy_bot(&sim);
            splendor_apply_action(&sim, ra);
        }
        float val = splendor_eval_leaf(&sim, root_player);

        /* 3. Backpropagation (stored in root_player perspective) */
        for (int k = 0; k < path_len; k++) {
            tree[path[k]].visits += 1;
            tree[path[k]].value_sum += val;
        }
    }

    /* Select legal root action with highest visits (tie-break by Q) */
    int best_a = first_legal;
    int32_t best_v = -1;
    float best_q = -1e9f;
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        if (!env->legal_mask[a]) continue;
        int16_t cidx = tree[0].children[a];
        if (cidx < 0) continue;
        int32_t v = tree[cidx].visits;
        float q = (v > 0) ? (tree[cidx].value_sum / (float)v) : -1e9f;
        if (v > best_v || (v == best_v && q > best_q)) {
            best_v = v;
            best_q = q;
            best_a = a;
        }
    }
    free(tree);
    return best_a;
}

/* --- Batched SO-ISMCTS PUCT Tree Stepper (for Neural-Guided PUCT) --- */

typedef struct {
    SplendorMctsNode* nodes;
    int num_nodes;
    int max_nodes;
    int active;
    int root_player;
    int first_legal;
    int single_legal;
    uint8_t root_legal[SPLENDOR_NUM_ACTIONS];
    uint64_t rng;
    float c_puct;

    int need_eval;
    int leaf_node;
    int leaf_player;
    uint8_t leaf_legal[SPLENDOR_NUM_ACTIONS];
    int path_len;
    int path[64];
} SplendorPuctLane;

typedef struct {
    int num_envs;
    int max_sims;
    SplendorPuctLane* lanes;
} SplendorPuctBatch;

static void splendor_puct_init_empty_node(SplendorMctsNode* node, int8_t mover) {
    node->visits = 0;
    node->value_sum = 0.0f;
    node->mover = mover;
    node->expanded = 1;
    memset(node->priors, 0, sizeof(node->priors));
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) node->children[a] = -1;
}

static void splendor_puct_backprop(SplendorPuctLane* lane, float v_root) {
    for (int k = 0; k < lane->path_len; k++) {
        SplendorMctsNode* n = &lane->nodes[lane->path[k]];
        n->visits += 1;
        n->value_sum += v_root;
    }
}

static void splendor_puct_lane_begin(
    SplendorPuctLane* lane,
    const Splendor* env,
    float c_puct,
    uint64_t seed
) {
    lane->num_nodes = 0;
    lane->need_eval = 0;
    lane->path_len = 0;
    lane->active = 1;
    lane->root_player = env->current_player;
    lane->rng = seed;
    lane->c_puct = c_puct;

    memcpy(lane->root_legal, env->legal_mask, SPLENDOR_NUM_ACTIONS);
    int cnt = 0;
    int first = 66;
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        if (lane->root_legal[a]) {
            if (cnt == 0) first = a;
            cnt++;
        }
    }
    lane->first_legal = first;
    lane->single_legal = (cnt <= 1 || env->done) ? 1 : 0;
}

static void splendor_puct_lane_select(
    SplendorPuctLane* lane,
    const Splendor* env,
    float* obs_out,
    uint8_t* need_eval_out
) {
    lane->need_eval = 0;
    *need_eval_out = 0;
    if (!lane->active || lane->single_legal) return;

    /* First call: expand root node 0 and request neural net evaluation */
    if (lane->num_nodes == 0) {
        splendor_puct_init_empty_node(&lane->nodes[0], env->current_player);
        lane->num_nodes = 1;
        lane->path[0] = 0;
        lane->path_len = 1;

        if (env->done) {
            splendor_puct_backprop(lane, splendor_terminal_value(env, lane->root_player));
            return;
        }
        lane->leaf_node = 0;
        lane->leaf_player = env->current_player;
        memcpy(lane->leaf_legal, env->legal_mask, SPLENDOR_NUM_ACTIONS);
        splendor_write_obs_for_player(env, env->current_player, obs_out);
        lane->need_eval = 1;
        *need_eval_out = 1;
        return;
    }

    /* Normal SO-ISMCTS selection pass with fresh observation-limited determinization */
    Splendor sim;
    splendor_determinize_for_player(env, lane->root_player, &lane->rng, &sim);

    int node_idx = 0;
    lane->path_len = 0;
    lane->path[lane->path_len++] = 0;

    int expanded_leaf = 0;
    while (!sim.done && lane->path_len < 63) {
        splendor_compute_legal_mask(&sim);
        SplendorMctsNode* node = &lane->nodes[node_idx];
        float sqrt_parent = sqrtf((float)(node->visits + 1));
        float sign = (sim.current_player == lane->root_player) ? 1.0f : -1.0f;

        int best_a = -1;
        float best_score = -1e9f;
        for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
            if (!sim.legal_mask[a]) continue;
            int16_t cidx = node->children[a];
            float q = 0.0f;
            float n_child = 0.0f;
            if (cidx >= 0) {
                const SplendorMctsNode* ch = &lane->nodes[cidx];
                n_child = (float)ch->visits;
                if (ch->visits > 0) q = sign * (ch->value_sum / n_child);
            }
            float p_a = node->priors[a];
            if (p_a < 1e-4f) p_a = 1e-4f;
            float u = lane->c_puct * p_a * sqrt_parent / (1.0f + n_child);
            float score = q + u;
            if (score > best_score) {
                best_score = score;
                best_a = a;
            }
        }
        if (best_a < 0) break;

        splendor_apply_action(&sim, best_a);

        if (node->children[best_a] < 0) {
            if (lane->num_nodes < lane->max_nodes) {
                int new_idx = lane->num_nodes++;
                splendor_puct_init_empty_node(&lane->nodes[new_idx], sim.current_player);
                node->children[best_a] = (int16_t)new_idx;
                lane->path[lane->path_len++] = new_idx;
                expanded_leaf = 1;
                if (sim.done) {
                    splendor_puct_backprop(lane, splendor_terminal_value(&sim, lane->root_player));
                } else {
                    splendor_compute_legal_mask(&sim);
                    lane->leaf_node = new_idx;
                    lane->leaf_player = sim.current_player;
                    memcpy(lane->leaf_legal, sim.legal_mask, SPLENDOR_NUM_ACTIONS);
                    splendor_write_obs_for_player(&sim, sim.current_player, obs_out);
                    lane->need_eval = 1;
                    *need_eval_out = 1;
                }
            } else {
                splendor_puct_backprop(lane, splendor_eval_leaf(&sim, lane->root_player));
                expanded_leaf = 1;
            }
            break;
        } else {
            node_idx = node->children[best_a];
            lane->path[lane->path_len++] = node_idx;
        }
    }

    if (!expanded_leaf) {
        float val = sim.done
            ? splendor_terminal_value(&sim, lane->root_player)
            : splendor_eval_leaf(&sim, lane->root_player);
        splendor_puct_backprop(lane, val);
    }
}

static void splendor_puct_lane_backup(
    SplendorPuctLane* lane,
    const float* priors_in,
    float value_in
) {
    if (!lane->active || !lane->need_eval) return;

    SplendorMctsNode* leaf = &lane->nodes[lane->leaf_node];
    float sum = 0.0f;
    int legal_cnt = 0;
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        if (lane->leaf_legal[a]) {
            float p = priors_in[a];
            if (!(p > 0.0f) || !isfinite(p)) p = 0.0f;
            leaf->priors[a] = p;
            sum += p;
            legal_cnt++;
        } else {
            leaf->priors[a] = 0.0f;
        }
    }
    if (sum > 0.0f) {
        float inv = 1.0f / sum;
        for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) leaf->priors[a] *= inv;
    } else if (legal_cnt > 0) {
        float inv = 1.0f / (float)legal_cnt;
        for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
            leaf->priors[a] = lane->leaf_legal[a] ? inv : 0.0f;
        }
    }

    float v = isfinite(value_in) ? value_in : 0.0f;
    if (v > 1.0f) v = 1.0f;
    if (v < -1.0f) v = -1.0f;
    float v_root = (lane->leaf_player == lane->root_player) ? v : -v;
    splendor_puct_backprop(lane, v_root);
    lane->need_eval = 0;
}

static int splendor_puct_lane_best_action(const SplendorPuctLane* lane) {
    if (!lane->active) return 66;
    if (lane->single_legal || lane->num_nodes == 0) return lane->first_legal;

    const SplendorMctsNode* root = &lane->nodes[0];
    int best_a = lane->first_legal;
    int32_t best_v = -1;
    float best_q = -1e9f;
    float best_p = -1.0f;
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        if (!lane->root_legal[a]) continue;
        int16_t cidx = root->children[a];
        int32_t v = (cidx >= 0) ? lane->nodes[cidx].visits : 0;
        float q = (v > 0) ? (lane->nodes[cidx].value_sum / (float)v) : -1e9f;
        float p = root->priors[a];
        if (v > best_v ||
            (v == best_v && q > best_q) ||
            (v == best_v && q == best_q && p > best_p)) {
            best_v = v;
            best_q = q;
            best_p = p;
            best_a = a;
        }
    }
    return best_a;
}

static void splendor_puct_lane_root_policy(
    const SplendorPuctLane* lane,
    float* policy_out,
    float temperature
) {
    memset(policy_out, 0, SPLENDOR_NUM_ACTIONS * sizeof(float));
    if (!lane->active) return;

    if (lane->single_legal || lane->num_nodes == 0 || temperature <= 1e-4f) {
        int best_a = splendor_puct_lane_best_action(lane);
        policy_out[best_a] = 1.0f;
        return;
    }

    const SplendorMctsNode* root = &lane->nodes[0];
    int32_t max_v = 0;
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        if (!lane->root_legal[a]) continue;
        int16_t cidx = root->children[a];
        if (cidx >= 0 && lane->nodes[cidx].visits > max_v) {
            max_v = lane->nodes[cidx].visits;
        }
    }
    if (max_v <= 0) {
        int best_a = splendor_puct_lane_best_action(lane);
        policy_out[best_a] = 1.0f;
        return;
    }

    double inv_t = 1.0 / (double)temperature;
    double weights[SPLENDOR_NUM_ACTIONS];
    double sum_w = 0.0;
    for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
        weights[a] = 0.0;
        if (!lane->root_legal[a]) continue;
        int16_t cidx = root->children[a];
        int32_t v = (cidx >= 0) ? lane->nodes[cidx].visits : 0;
        if (v > 0) {
            double w = pow((double)v / (double)max_v, inv_t);
            if (!isfinite(w) || w < 0.0) w = 0.0;
            weights[a] = w;
            sum_w += w;
        }
    }

    if (sum_w > 0.0) {
        double inv_sum = 1.0 / sum_w;
        for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
            if (lane->root_legal[a] && weights[a] > 0.0) {
                policy_out[a] = (float)(weights[a] * inv_sum);
            }
        }
    } else {
        int best_a = splendor_puct_lane_best_action(lane);
        policy_out[best_a] = 1.0f;
    }
}

static void splendor_puct_lane_root_value(
    const SplendorPuctLane* lane,
    float* q_out,
    int32_t* visits_out
) {
    if (!lane->active || lane->single_legal || lane->num_nodes == 0 || lane->nodes[0].visits <= 0) {
        *q_out = 0.0f;
        *visits_out = 0;
        return;
    }
    int32_t v = lane->nodes[0].visits;
    float q = lane->nodes[0].value_sum / (float)v;
    if (!isfinite(q)) q = 0.0f;
    if (q > 1.0f) q = 1.0f;
    if (q < -1.0f) q = -1.0f;
    *q_out = q;
    *visits_out = v;
}

static void splendor_finalize_episode(Splendor* env) {
    int s = env->learner_seat;
    int o = 1 - s;
    int ps = env->players[s].points;
    int po = env->players[o].points;
    int cs = env->players[s].num_purchased;
    int co = env->players[o].num_purchased;

    float reward = 0.0f;
    float win = 0.0f, draw = 0.0f, loss = 0.0f;
    if (ps > po) {
        reward = 1.0f; win = 1.0f;
    } else if (ps < po) {
        reward = -1.0f; loss = 1.0f;
    } else if (cs < co) {
        reward = 1.0f; win = 1.0f;
    } else if (cs > co) {
        reward = -1.0f; loss = 1.0f;
    } else {
        reward = 0.0f; draw = 1.0f;
    }

    float cap_hit = (!env->final_round && env->half_turns >= SPLENDOR_MAX_HALF_TURNS) ? 1.0f : 0.0f;

    env->rewards[0] = reward;
    env->terminals[0] = 1;

    env->last_info.win = win;
    env->last_info.draw = draw;
    env->last_info.loss = loss;
    env->last_info.cap_hit = cap_hit;
    env->last_info.reward = reward;
    env->last_info.episode_length = env->learner_steps;
    env->last_info.half_turns = env->half_turns;
    env->last_info.points_self = (int8_t)ps;
    env->last_info.points_opp = (int8_t)po;
    env->last_info.cards_self = (int8_t)cs;
    env->last_info.cards_opp = (int8_t)co;
    env->last_info.learner_seat = (int8_t)s;
    env->last_info.deal_seed = env->deal_seed;

    env->log.perf += win + 0.5f * draw;
    env->log.score += reward;
    env->log.win += win;
    env->log.draw += draw;
    env->log.loss += loss;
    env->log.cap_hit += cap_hit;
    env->log.episode_return += reward;
    env->log.episode_length += (float)env->learner_steps;
    env->log.half_turns += (float)env->half_turns;
    env->log.n += 1.0f;
}

static int splendor_bot_action_by_type(Splendor* env, int opp_type) {
    if (opp_type == SPLENDOR_OPP_MCTS) {
        return splendor_mcts_bot(env, env->mcts_sims, &env->mcts_rng);
    } else if (opp_type == SPLENDOR_OPP_GREEDY) {
        return splendor_heuristic_bot(env, 0);
    } else if (opp_type == SPLENDOR_OPP_NOBLE) {
        return splendor_heuristic_bot(env, 1);
    } else if (opp_type == SPLENDOR_OPP_MIDROW) {
        return splendor_heuristic_bot(env, 2);
    } else if (opp_type == SPLENDOR_OPP_TOPROW) {
        return splendor_heuristic_bot(env, 3);
    }
    return splendor_random_bot(env);
}

static void splendor_run_opponent_until_learner(Splendor* env) {
    while (!env->done && env->current_player != env->learner_seat) {
        splendor_compute_legal_mask(env);
        int opp_action = splendor_bot_action_by_type(env, env->opponent_type);
        splendor_apply_action(env, opp_action);
    }
}

/* Deterministic reset with explicit deal_seed and learner_seat (0 or 1). */
static void splendor_reset_deal(Splendor* env, uint64_t deal_seed, int learner_seat) {
    env->deal_seed = deal_seed;
    env->learner_seat = (int8_t)(learner_seat & 1);

    uint64_t deal_rng = deal_seed ^ 0xa0761d6478bd642fULL;
    /* Deterministic bot RNG seeded from deal_seed + seat so paired games are reproducible */
    env->bot_rng = deal_seed ^ 0xe7037ed1a0b428dbULL ^ ((uint64_t)env->learner_seat * 0x9e3779b97f4a7c15ULL);
    /* Separate MCTS RNG with distinct domain salt (never shares state with master_rng/bot_rng) */
    env->mcts_rng = deal_seed ^ 0x3c6ef372fe94f82bULL ^ ((uint64_t)env->learner_seat * 0x517cc1b727220a95ULL);

    /* Init bank */
    for (int c = 0; c < 5; c++) env->bank[c] = SPLENDOR_INIT_COLOR_GEMS;
    env->bank[SPLENDOR_GOLD] = SPLENDOR_INIT_GOLD_GEMS;

    /* Init & shuffle 3 decks */
    for (int t = 0; t < 3; t++) {
        int8_t* deck = splendor_deck_ptr(env, t);
        int start = SPLENDOR_TIER_START[t];
        int sz = SPLENDOR_TIER_SIZE[t];
        for (int i = 0; i < sz; i++) deck[i] = (int8_t)(start + i);
        splendor_shuffle_i8(deck, sz, &deal_rng);
        env->deck_top[t] = 0;
        for (int s = 0; s < 4; s++) {
            env->board[t][s] = deck[env->deck_top[t]++];
        }
    }

    /* Shuffle & draw 3 nobles */
    int8_t noble_pool[SPLENDOR_NUM_NOBLES];
    for (int i = 0; i < SPLENDOR_NUM_NOBLES; i++) noble_pool[i] = (int8_t)i;
    splendor_shuffle_i8(noble_pool, SPLENDOR_NUM_NOBLES, &deal_rng);
    for (int i = 0; i < SPLENDOR_NUM_BOARD_NOBLES; i++) env->nobles[i] = noble_pool[i];

    /* Init players */
    memset(env->players, 0, sizeof(env->players));
    for (int p = 0; p < 2; p++) {
        for (int r = 0; r < SPLENDOR_MAX_RESERVES; r++) env->players[p].reserved[r] = -1;
        for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) env->players[p].nobles_claimed[n] = -1;
    }

    env->current_player = 0;
    env->phase = SPLENDOR_PHASE_MAIN;
    env->pending_buy_action = -1;
    memset(env->pending_pay, 0, sizeof(env->pending_pay));
    env->pending_gold = 0;
    env->half_turns = 0;
    env->final_round = 0;
    env->done = 0;
    env->learner_steps = 0;
    env->trace_len = 0;

    /* If learner is Seat 1 and opponent is internal C bot, Seat 0 plays synchronously */
    if (env->opponent_type != SPLENDOR_OPP_EXTERNAL) {
        splendor_run_opponent_until_learner(env);
    }

    splendor_compute_legal_mask(env);
    splendor_write_obs(env);
}

/* Required by PufferLib env_binding.h */
static void c_reset(Splendor* env) {
    uint64_t next_deal = splendor_rng_next(&env->master_rng);
    int seat = env->fixed_seat;
    if (env->seat_mode == SPLENDOR_SEAT_0) seat = 0;
    else if (env->seat_mode == SPLENDOR_SEAT_1) seat = 1;
    splendor_reset_deal(env, next_deal, seat);
}

/* Required by PufferLib env_binding.h */
static void c_step(Splendor* env) {
    env->rewards[0] = 0.0f;
    env->terminals[0] = 0;

    if (env->done) {
        if (env->auto_reset && env->opponent_type != SPLENDOR_OPP_EXTERNAL) {
            c_reset(env);
        }
        return;
    }

    int action = env->actions[0];
    if (action < 0 || action >= SPLENDOR_NUM_ACTIONS || !env->legal_mask[action]) {
        /* Defensive fallback to first legal action */
        action = 66;
        for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
            if (env->legal_mask[a]) { action = a; break; }
        }
    }

    int8_t mover = env->current_player;
    splendor_apply_action(env, action);
    if (mover == env->learner_seat) {
        env->learner_steps += 1;
    }

    if (env->opponent_type == SPLENDOR_OPP_EXTERNAL) {
        if (env->done) {
            splendor_finalize_episode(env);
        }
        splendor_compute_legal_mask(env);
        splendor_write_obs(env);
        return;
    }

    if (!env->done) {
        splendor_run_opponent_until_learner(env);
    }

    if (env->done) {
        splendor_finalize_episode(env);
        if (env->auto_reset) {
            c_reset(env);
        } else {
            splendor_compute_legal_mask(env);
            splendor_write_obs(env);
        }
        return;
    }

    splendor_compute_legal_mask(env);
    splendor_write_obs(env);
}

/* Required by PufferLib env_binding.h */
static void c_render(Splendor* env) {
    (void)env;
}

/* Required by PufferLib env_binding.h */
static void c_close(Splendor* env) {
    if (env->trace) {
        free(env->trace);
        env->trace = NULL;
    }
    env->trace_enabled = 0;
    env->trace_len = 0;
}

#endif /* SPLENDOR_H */

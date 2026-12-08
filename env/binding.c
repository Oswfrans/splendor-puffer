#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <time.h>
#include "splendor.h"

#define Env Splendor

/* Forward declarations for custom methods (implemented after env_binding.h) */
static PyObject* py_vec_reset_seed(PyObject* self, PyObject* args);
static PyObject* py_vec_reset_deals(PyObject* self, PyObject* args);
static PyObject* py_vec_get_state(PyObject* self, PyObject* args);
static PyObject* py_vec_set_state(PyObject* self, PyObject* args);
static PyObject* py_vec_get_last_info(PyObject* self, PyObject* args);
static PyObject* py_vec_set_trace(PyObject* self, PyObject* args);
static PyObject* py_vec_get_trace(PyObject* self, PyObject* args);
static PyObject* py_env_reset_deal(PyObject* self, PyObject* args);
static PyObject* py_env_get_state(PyObject* self, PyObject* args);
static PyObject* py_env_set_state(PyObject* self, PyObject* args);
static PyObject* py_env_get_last_info(PyObject* self, PyObject* args);
static PyObject* py_get_cards(PyObject* self, PyObject* args);
static PyObject* py_get_nobles(PyObject* self, PyObject* args);
static PyObject* py_bench_c(PyObject* self, PyObject* args);
static PyObject* py_vec_mcts_action(PyObject* self, PyObject* args);
static PyObject* py_env_mcts_action(PyObject* self, PyObject* args);
static PyObject* py_mcts_vs_greedy_match(PyObject* self, PyObject* args);
static PyObject* py_bot_vs_bot_match(PyObject* self, PyObject* args);
static PyObject* py_vec_step_masked(PyObject* self, PyObject* args);
static PyObject* py_vec_get_turn_info(PyObject* self, PyObject* args);
static PyObject* py_vec_reset_lanes(PyObject* self, PyObject* args);
static PyObject* py_puct_create(PyObject* self, PyObject* args);
static PyObject* py_puct_begin(PyObject* self, PyObject* args);
static PyObject* py_puct_select_leaves(PyObject* self, PyObject* args);
static PyObject* py_puct_backup(PyObject* self, PyObject* args);
static PyObject* py_puct_best_actions(PyObject* self, PyObject* args);
static PyObject* py_puct_root_policy(PyObject* self, PyObject* args);
static PyObject* py_puct_root_values(PyObject* self, PyObject* args);
static PyObject* py_puct_destroy(PyObject* self, PyObject* args);

#define MY_METHODS \
    {"vec_reset_seed", py_vec_reset_seed, METH_VARARGS, "Deterministic vec reset with seed"}, \
    {"vec_reset_deals", py_vec_reset_deals, METH_VARARGS, "Reset each lane with explicit deal_seeds and optional seats"}, \
    {"vec_get_state", py_vec_get_state, METH_VARARGS, "Get full internal game state for a lane"}, \
    {"vec_set_state", py_vec_set_state, METH_VARARGS, "Inject internal game state for a lane"}, \
    {"vec_get_last_info", py_vec_get_last_info, METH_VARARGS, "Get last completed episode info for a lane"}, \
    {"vec_set_trace", py_vec_set_trace, METH_VARARGS, "Enable/disable replay trace for a lane"}, \
    {"vec_get_trace", py_vec_get_trace, METH_VARARGS, "Get recorded replay trace for a lane"}, \
    {"env_reset_deal", py_env_reset_deal, METH_VARARGS, "Scalar reset with explicit deal_seed and learner_seat"}, \
    {"env_get_state", py_env_get_state, METH_VARARGS, "Scalar get full internal game state"}, \
    {"env_set_state", py_env_set_state, METH_VARARGS, "Scalar inject internal game state"}, \
    {"env_get_last_info", py_env_get_last_info, METH_VARARGS, "Scalar get last completed episode info"}, \
    {"get_cards", py_get_cards, METH_NOARGS, "Return official 90-card table"}, \
    {"get_nobles", py_get_nobles, METH_NOARGS, "Return official 10-noble table"}, \
    {"bench_c", py_bench_c, METH_VARARGS, "Run pure C throughput benchmark"}, \
    {"vec_mcts_action", py_vec_mcts_action, METH_VARARGS, "Compute observation-limited MCTS action for a lane without mutating env RNGs"}, \
    {"env_mcts_action", py_env_mcts_action, METH_VARARGS, "Compute observation-limited MCTS action for a scalar env without mutating env RNGs"}, \
    {"mcts_vs_greedy_match", py_mcts_vs_greedy_match, METH_VARARGS, "Run paired seat-swapped MctsBot vs GreedyBot match in pure C"}, \
    {"bot_vs_bot_match", py_bot_vs_bot_match, METH_VARARGS, "Run paired seat-swapped match between any two built-in C bots"}, \
    {"vec_step_masked", py_vec_step_masked, METH_VARARGS, "Step only lanes where active_mask[i] != 0"}, \
    {"vec_get_turn_info", py_vec_get_turn_info, METH_VARARGS, "Return (current_players_i32, learner_seats_i32, dones_u8)"}, \
    {"vec_reset_lanes", py_vec_reset_lanes, METH_VARARGS, "Reset only lanes where reset_mask[i] != 0"}, \
    {"puct_create", py_puct_create, METH_VARARGS, "Allocate batched SO-ISMCTS PUCT trees"}, \
    {"puct_begin", py_puct_begin, METH_VARARGS, "Initialize PUCT roots for active lanes"}, \
    {"puct_select_leaves", py_puct_select_leaves, METH_VARARGS, "Run 1 PUCT selection pass per active lane and write leaf obs"}, \
    {"puct_backup", py_puct_backup, METH_VARARGS, "Populate leaf priors and backpropagate neural values"}, \
    {"puct_best_actions", py_puct_best_actions, METH_VARARGS, "Write highest-visit legal root actions"}, \
    {"puct_root_policy", py_puct_root_policy, METH_VARARGS, "Write normalized 67-dim root visit distribution per active lane"}, \
    {"puct_root_values", py_puct_root_values, METH_VARARGS, "Write root mean Q value and optional visit count per lane"}, \
    {"puct_destroy", py_puct_destroy, METH_VARARGS, "Free batched PUCT trees"}

#include "env_binding.h"

static int unpack_optional_int(PyObject* kwargs, const char* key, int default_val) {
    if (!kwargs) return default_val;
    PyObject* val = PyDict_GetItemString(kwargs, key);
    if (!val) return default_val;
    if (PyBool_Check(val)) return (val == Py_True) ? 1 : 0;
    if (PyLong_Check(val)) return (int)PyLong_AsLong(val);
    return default_val;
}

static int my_init(Env* env, PyObject* args, PyObject* kwargs) {
    (void)args;
    int seed = unpack_optional_int(kwargs, "seed", 0);
    env->opponent_type = unpack_optional_int(kwargs, "opponent", SPLENDOR_OPP_GREEDY);
    env->seat_mode = unpack_optional_int(kwargs, "seat_mode", SPLENDOR_SEAT_BALANCED);
    env->auto_reset = unpack_optional_int(kwargs, "auto_reset", 1);
    env->mcts_sims = unpack_optional_int(kwargs, "mcts_sims", SPLENDOR_DEFAULT_MCTS_SIMS);
    if (env->mcts_sims < 1) env->mcts_sims = 1;
    if (env->mcts_sims > 4096) env->mcts_sims = 4096;

    if (env->seat_mode == SPLENDOR_SEAT_0) {
        env->fixed_seat = 0;
    } else if (env->seat_mode == SPLENDOR_SEAT_1) {
        env->fixed_seat = 1;
    } else {
        env->fixed_seat = (seed & 1);
    }

    env->master_rng = (uint64_t)(uint32_t)seed * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
    env->trace_enabled = 0;
    env->trace_len = 0;
    env->trace = NULL;
    memset(&env->last_info, 0, sizeof(env->last_info));

    c_reset(env);
    return 0;
}

static int my_log(PyObject* dict, Log* log) {
    assign_to_dict(dict, "perf", log->perf);
    assign_to_dict(dict, "score", log->score);
    assign_to_dict(dict, "win", log->win);
    assign_to_dict(dict, "draw", log->draw);
    assign_to_dict(dict, "loss", log->loss);
    assign_to_dict(dict, "cap_hit", log->cap_hit);
    assign_to_dict(dict, "episode_return", log->episode_return);
    assign_to_dict(dict, "episode_length", log->episode_length);
    assign_to_dict(dict, "half_turns", log->half_turns);
    return 0;
}

/* --- Helpers for Python dict conversion --- */

static PyObject* i8_list(const int8_t* arr, int n) {
    PyObject* lst = PyList_New(n);
    if (!lst) return NULL;
    for (int i = 0; i < n; i++) {
        PyList_SET_ITEM(lst, i, PyLong_FromLong((long)arr[i]));
    }
    return lst;
}

static PyObject* u8_list(const uint8_t* arr, int n) {
    PyObject* lst = PyList_New(n);
    if (!lst) return NULL;
    for (int i = 0; i < n; i++) {
        PyList_SET_ITEM(lst, i, PyLong_FromLong((long)arr[i]));
    }
    return lst;
}

static int set_item_steal(PyObject* dict, const char* key, PyObject* val) {
    if (!val) return -1;
    int rc = PyDict_SetItemString(dict, key, val);
    Py_DECREF(val);
    return rc;
}

static PyObject* splendor_state_to_pydict(const Splendor* env) {
    PyObject* d = PyDict_New();
    if (!d) return NULL;

    if (set_item_steal(d, "bank", i8_list(env->bank, 6)) < 0) goto fail;

    PyObject* board = PyList_New(3);
    if (!board) goto fail;
    for (int t = 0; t < 3; t++) {
        PyObject* row = i8_list(env->board[t], 4);
        if (!row) { Py_DECREF(board); goto fail; }
        PyList_SET_ITEM(board, t, row);
    }
    if (set_item_steal(d, "board", board) < 0) goto fail;

    PyObject* decks = PyList_New(3);
    if (!decks) goto fail;
    PyObject* d0 = i8_list(env->deck0, 40);
    PyObject* d1 = i8_list(env->deck1, 30);
    PyObject* d2 = i8_list(env->deck2, 20);
    if (!d0 || !d1 || !d2) {
        Py_XDECREF(d0); Py_XDECREF(d1); Py_XDECREF(d2); Py_DECREF(decks);
        goto fail;
    }
    PyList_SET_ITEM(decks, 0, d0);
    PyList_SET_ITEM(decks, 1, d1);
    PyList_SET_ITEM(decks, 2, d2);
    if (set_item_steal(d, "decks", decks) < 0) goto fail;
    if (set_item_steal(d, "deck_top", i8_list(env->deck_top, 3)) < 0) goto fail;
    if (set_item_steal(d, "nobles", i8_list(env->nobles, 3)) < 0) goto fail;

    PyObject* players = PyList_New(2);
    if (!players) goto fail;
    for (int p = 0; p < 2; p++) {
        const SplendorPlayer* pl = &env->players[p];
        PyObject* pd = PyDict_New();
        if (!pd) { Py_DECREF(players); goto fail; }
        if (set_item_steal(pd, "gems", i8_list(pl->gems, 6)) < 0 ||
            set_item_steal(pd, "bonuses", i8_list(pl->bonuses, 5)) < 0 ||
            set_item_steal(pd, "points", PyLong_FromLong(pl->points)) < 0 ||
            set_item_steal(pd, "num_purchased", PyLong_FromLong(pl->num_purchased)) < 0 ||
            set_item_steal(pd, "purchased", i8_list(pl->purchased, pl->num_purchased)) < 0 ||
            set_item_steal(pd, "num_reserved", PyLong_FromLong(pl->num_reserved)) < 0 ||
            set_item_steal(pd, "reserved", i8_list(pl->reserved, pl->num_reserved)) < 0 ||
            set_item_steal(pd, "reserved_blind", i8_list(pl->reserved_blind, pl->num_reserved)) < 0 ||
            set_item_steal(pd, "nobles_claimed", i8_list(pl->nobles_claimed, pl->num_nobles)) < 0) {
            Py_DECREF(pd);
            Py_DECREF(players);
            goto fail;
        }
        PyList_SET_ITEM(players, p, pd);
    }
    if (set_item_steal(d, "players", players) < 0) goto fail;

    if (set_item_steal(d, "current_player", PyLong_FromLong(env->current_player)) < 0 ||
        set_item_steal(d, "learner_seat", PyLong_FromLong(env->learner_seat)) < 0 ||
        set_item_steal(d, "phase", PyLong_FromLong(env->phase)) < 0 ||
        set_item_steal(d, "pending_buy_action", PyLong_FromLong(env->pending_buy_action)) < 0 ||
        set_item_steal(d, "pending_pay", i8_list(env->pending_pay, 5)) < 0 ||
        set_item_steal(d, "pending_gold", PyLong_FromLong(env->pending_gold)) < 0 ||
        set_item_steal(d, "half_turns", PyLong_FromLong(env->half_turns)) < 0 ||
        set_item_steal(d, "final_round", PyLong_FromLong(env->final_round)) < 0 ||
        set_item_steal(d, "done", PyLong_FromLong(env->done)) < 0 ||
        set_item_steal(d, "learner_steps", PyLong_FromLong(env->learner_steps)) < 0 ||
        set_item_steal(d, "deal_seed", PyLong_FromUnsignedLongLong(env->deal_seed)) < 0 ||
        set_item_steal(d, "bot_rng", PyLong_FromUnsignedLongLong(env->bot_rng)) < 0 ||
        set_item_steal(d, "master_rng", PyLong_FromUnsignedLongLong(env->master_rng)) < 0 ||
        set_item_steal(d, "mcts_rng", PyLong_FromUnsignedLongLong(env->mcts_rng)) < 0 ||
        set_item_steal(d, "legal_mask", u8_list(env->legal_mask, SPLENDOR_NUM_ACTIONS)) < 0) {
        goto fail;
    }

    return d;

fail:
    Py_DECREF(d);
    return NULL;
}

static int read_seq_i8_checked(PyObject* seq, int8_t* dst, int max_n, int min_val, int max_val, const char* name) {
    PyObject* fast = PySequence_Fast(seq, "expected sequence");
    if (!fast) return -1;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    if (n > max_n) {
        Py_DECREF(fast);
        PyErr_Format(PyExc_ValueError, "%s length %zd exceeds max %d", name, n, max_n);
        return -1;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        long val = PyLong_AsLong(PySequence_Fast_GET_ITEM(fast, i));
        if (val == -1 && PyErr_Occurred()) {
            Py_DECREF(fast);
            return -1;
        }
        if (val < min_val || val > max_val) {
            Py_DECREF(fast);
            PyErr_Format(PyExc_ValueError, "%s[%zd]=%ld out of range [%d, %d]", name, i, val, min_val, max_val);
            return -1;
        }
        dst[i] = (int8_t)val;
    }
    Py_DECREF(fast);
    return (int)n;
}

static int parse_int_range(PyObject* v, long min_val, long max_val, const char* name, long* out) {
    long val = PyLong_AsLong(v);
    if (val == -1 && PyErr_Occurred()) return -1;
    if (val < min_val || val > max_val) {
        PyErr_Format(PyExc_ValueError, "%s=%ld out of range [%ld, %ld]", name, val, min_val, max_val);
        return -1;
    }
    *out = val;
    return 0;
}

static int splendor_state_from_pydict(Splendor* env, PyObject* d) {
    if (!PyDict_Check(d)) {
        PyErr_SetString(PyExc_TypeError, "state must be a dict");
        return -1;
    }

    /* Stage all mutations into a temporary copy; commit only if valid. */
    Splendor tmp = *env;
    PyObject* v = NULL;
    long lv = 0;

    if ((v = PyDict_GetItemString(d, "bank"))) {
        if (read_seq_i8_checked(v, tmp.bank, 6, 0, 10, "bank") < 0) return -1;
    }
    if ((v = PyDict_GetItemString(d, "nobles"))) {
        if (read_seq_i8_checked(v, tmp.nobles, 3, -1, SPLENDOR_NUM_NOBLES - 1, "nobles") < 0) return -1;
    }
    if ((v = PyDict_GetItemString(d, "deck_top"))) {
        if (read_seq_i8_checked(v, tmp.deck_top, 3, 0, 40, "deck_top") < 0) return -1;
        for (int t = 0; t < 3; t++) {
            if (tmp.deck_top[t] > SPLENDOR_TIER_SIZE[t]) {
                PyErr_Format(PyExc_ValueError, "deck_top[%d]=%d exceeds tier size %d", t, tmp.deck_top[t], SPLENDOR_TIER_SIZE[t]);
                return -1;
            }
        }
    }

    if ((v = PyDict_GetItemString(d, "board"))) {
        PyObject* fast = PySequence_Fast(v, "board must be sequence of 3 rows");
        if (!fast) return -1;
        if (PySequence_Fast_GET_SIZE(fast) != 3) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_ValueError, "board must have 3 rows");
            return -1;
        }
        for (int t = 0; t < 3; t++) {
            if (read_seq_i8_checked(PySequence_Fast_GET_ITEM(fast, t), tmp.board[t], 4, -1, SPLENDOR_NUM_CARDS - 1, "board") < 0) {
                Py_DECREF(fast);
                return -1;
            }
        }
        Py_DECREF(fast);
    }

    if ((v = PyDict_GetItemString(d, "decks"))) {
        PyObject* fast = PySequence_Fast(v, "decks must be sequence of 3 decks");
        if (!fast) return -1;
        if (PySequence_Fast_GET_SIZE(fast) != 3) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_ValueError, "decks must have 3 entries");
            return -1;
        }
        if (read_seq_i8_checked(PySequence_Fast_GET_ITEM(fast, 0), tmp.deck0, 40, 0, SPLENDOR_NUM_CARDS - 1, "deck0") < 0 ||
            read_seq_i8_checked(PySequence_Fast_GET_ITEM(fast, 1), tmp.deck1, 30, 0, SPLENDOR_NUM_CARDS - 1, "deck1") < 0 ||
            read_seq_i8_checked(PySequence_Fast_GET_ITEM(fast, 2), tmp.deck2, 20, 0, SPLENDOR_NUM_CARDS - 1, "deck2") < 0) {
            Py_DECREF(fast);
            return -1;
        }
        Py_DECREF(fast);
    }

    if ((v = PyDict_GetItemString(d, "players"))) {
        PyObject* fast = PySequence_Fast(v, "players must be sequence of 2 dicts");
        if (!fast) return -1;
        if (PySequence_Fast_GET_SIZE(fast) != 2) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_ValueError, "players must have 2 entries");
            return -1;
        }
        for (int p = 0; p < 2; p++) {
            PyObject* pd = PySequence_Fast_GET_ITEM(fast, p);
            if (!PyDict_Check(pd)) {
                Py_DECREF(fast);
                PyErr_SetString(PyExc_TypeError, "each player entry must be a dict");
                return -1;
            }
            SplendorPlayer* pl = &tmp.players[p];
            PyObject* pv = NULL;
            if ((pv = PyDict_GetItemString(pd, "gems"))) {
                if (read_seq_i8_checked(pv, pl->gems, 6, 0, 20, "player.gems") < 0) { Py_DECREF(fast); return -1; }
            }
            if ((pv = PyDict_GetItemString(pd, "bonuses"))) {
                if (read_seq_i8_checked(pv, pl->bonuses, 5, 0, 90, "player.bonuses") < 0) { Py_DECREF(fast); return -1; }
            }
            if ((pv = PyDict_GetItemString(pd, "points"))) {
                if (parse_int_range(pv, 0, 127, "player.points", &lv) < 0) { Py_DECREF(fast); return -1; }
                pl->points = (int8_t)lv;
            }
            if ((pv = PyDict_GetItemString(pd, "purchased"))) {
                int cnt = read_seq_i8_checked(pv, pl->purchased, SPLENDOR_NUM_CARDS, 0, SPLENDOR_NUM_CARDS - 1, "player.purchased");
                if (cnt < 0) { Py_DECREF(fast); return -1; }
                pl->num_purchased = (int8_t)cnt;
            }
            if ((pv = PyDict_GetItemString(pd, "num_purchased"))) {
                if (parse_int_range(pv, 0, SPLENDOR_NUM_CARDS, "player.num_purchased", &lv) < 0) { Py_DECREF(fast); return -1; }
                pl->num_purchased = (int8_t)lv;
            }
            if ((pv = PyDict_GetItemString(pd, "reserved"))) {
                for (int r = 0; r < SPLENDOR_MAX_RESERVES; r++) {
                    pl->reserved[r] = -1;
                    pl->reserved_blind[r] = 0;
                }
                int cnt = read_seq_i8_checked(pv, pl->reserved, SPLENDOR_MAX_RESERVES, -1, SPLENDOR_NUM_CARDS - 1, "player.reserved");
                if (cnt < 0) { Py_DECREF(fast); return -1; }
                pl->num_reserved = (int8_t)cnt;
            }
            if ((pv = PyDict_GetItemString(pd, "num_reserved"))) {
                if (parse_int_range(pv, 0, SPLENDOR_MAX_RESERVES, "player.num_reserved", &lv) < 0) { Py_DECREF(fast); return -1; }
                pl->num_reserved = (int8_t)lv;
            }
            if ((pv = PyDict_GetItemString(pd, "reserved_blind"))) {
                if (read_seq_i8_checked(pv, pl->reserved_blind, SPLENDOR_MAX_RESERVES, 0, 1, "player.reserved_blind") < 0) { Py_DECREF(fast); return -1; }
            }
            if ((pv = PyDict_GetItemString(pd, "nobles_claimed"))) {
                for (int n = 0; n < SPLENDOR_NUM_BOARD_NOBLES; n++) pl->nobles_claimed[n] = -1;
                int cnt = read_seq_i8_checked(pv, pl->nobles_claimed, SPLENDOR_NUM_BOARD_NOBLES, -1, SPLENDOR_NUM_NOBLES - 1, "player.nobles_claimed");
                if (cnt < 0) { Py_DECREF(fast); return -1; }
                pl->num_nobles = (int8_t)cnt;
            }
        }
        Py_DECREF(fast);
    }

    if ((v = PyDict_GetItemString(d, "current_player"))) {
        if (parse_int_range(v, 0, 1, "current_player", &lv) < 0) return -1;
        tmp.current_player = (int8_t)lv;
    }
    if ((v = PyDict_GetItemString(d, "learner_seat"))) {
        if (parse_int_range(v, 0, 1, "learner_seat", &lv) < 0) return -1;
        tmp.learner_seat = (int8_t)lv;
    }
    if ((v = PyDict_GetItemString(d, "phase"))) {
        if (parse_int_range(v, 0, 3, "phase", &lv) < 0) return -1;
        tmp.phase = (int8_t)lv;
    }
    if ((v = PyDict_GetItemString(d, "pending_buy_action"))) {
        if (parse_int_range(v, -1, 44, "pending_buy_action", &lv) < 0) return -1;
        if (lv != -1 && lv < 30) {
            PyErr_Format(PyExc_ValueError, "pending_buy_action=%ld must be -1 or in [30, 44]", lv);
            return -1;
        }
        tmp.pending_buy_action = (int8_t)lv;
    }
    if ((v = PyDict_GetItemString(d, "pending_pay"))) {
        if (read_seq_i8_checked(v, tmp.pending_pay, 5, 0, 7, "pending_pay") < 0) return -1;
    }
    if ((v = PyDict_GetItemString(d, "pending_gold"))) {
        if (parse_int_range(v, 0, 5, "pending_gold", &lv) < 0) return -1;
        tmp.pending_gold = (int8_t)lv;
    }
    if ((v = PyDict_GetItemString(d, "half_turns"))) {
        if (parse_int_range(v, 0, SPLENDOR_MAX_HALF_TURNS, "half_turns", &lv) < 0) return -1;
        tmp.half_turns = (int16_t)lv;
    }
    if ((v = PyDict_GetItemString(d, "final_round"))) {
        if (parse_int_range(v, 0, 1, "final_round", &lv) < 0) return -1;
        tmp.final_round = (int8_t)lv;
    }
    if ((v = PyDict_GetItemString(d, "done"))) {
        if (parse_int_range(v, 0, 1, "done", &lv) < 0) return -1;
        tmp.done = (int8_t)lv;
    }
    if ((v = PyDict_GetItemString(d, "learner_steps"))) {
        if (parse_int_range(v, 0, 10000, "learner_steps", &lv) < 0) return -1;
        tmp.learner_steps = (int16_t)lv;
    }
    if ((v = PyDict_GetItemString(d, "deal_seed"))) {
        unsigned long long uv = PyLong_AsUnsignedLongLong(v);
        if (uv == (unsigned long long)-1 && PyErr_Occurred()) return -1;
        tmp.deal_seed = (uint64_t)uv;
    }
    if ((v = PyDict_GetItemString(d, "bot_rng"))) {
        unsigned long long uv = PyLong_AsUnsignedLongLong(v);
        if (uv == (unsigned long long)-1 && PyErr_Occurred()) return -1;
        tmp.bot_rng = (uint64_t)uv;
    }
    if ((v = PyDict_GetItemString(d, "master_rng"))) {
        unsigned long long uv = PyLong_AsUnsignedLongLong(v);
        if (uv == (unsigned long long)-1 && PyErr_Occurred()) return -1;
        tmp.master_rng = (uint64_t)uv;
    }
    if ((v = PyDict_GetItemString(d, "mcts_rng"))) {
        unsigned long long uv = PyLong_AsUnsignedLongLong(v);
        if (uv == (unsigned long long)-1 && PyErr_Occurred()) return -1;
        tmp.mcts_rng = (uint64_t)uv;
    }

    *env = tmp;
    splendor_compute_legal_mask(env);
    splendor_write_obs(env);
    return 0;
}

static PyObject* splendor_epinfo_to_pydict(const SplendorEpInfo* info) {
    PyObject* d = PyDict_New();
    if (!d) return NULL;
    set_item_steal(d, "win", PyFloat_FromDouble(info->win));
    set_item_steal(d, "draw", PyFloat_FromDouble(info->draw));
    set_item_steal(d, "loss", PyFloat_FromDouble(info->loss));
    set_item_steal(d, "cap_hit", PyFloat_FromDouble(info->cap_hit));
    set_item_steal(d, "reward", PyFloat_FromDouble(info->reward));
    set_item_steal(d, "episode_length", PyLong_FromLong(info->episode_length));
    set_item_steal(d, "half_turns", PyLong_FromLong(info->half_turns));
    set_item_steal(d, "points_self", PyLong_FromLong(info->points_self));
    set_item_steal(d, "points_opp", PyLong_FromLong(info->points_opp));
    set_item_steal(d, "cards_self", PyLong_FromLong(info->cards_self));
    set_item_steal(d, "cards_opp", PyLong_FromLong(info->cards_opp));
    set_item_steal(d, "learner_seat", PyLong_FromLong(info->learner_seat));
    set_item_steal(d, "deal_seed", PyLong_FromUnsignedLongLong(info->deal_seed));
    return d;
}

/* --- Custom Method Implementations --- */

static PyObject* py_vec_reset_seed(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    long long seed = 0;
    if (!PyArg_ParseTuple(args, "KL", &handle_u, &seed)) return NULL;
    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || vec->num_envs <= 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid vec_env handle");
        return NULL;
    }
    uint64_t seed_u = (uint64_t)seed;
    uint64_t n_u = (uint64_t)vec->num_envs;
    for (int i = 0; i < vec->num_envs; i++) {
        Splendor* env = vec->envs[i];
        uint64_t lane_seed = (uint64_t)(uint32_t)i + seed_u * n_u;
        env->master_rng = lane_seed * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
        if (env->rewards) env->rewards[0] = 0.0f;
        if (env->terminals) env->terminals[0] = 0;
        c_reset(env);
    }
    Py_RETURN_NONE;
}

static PyObject* py_vec_reset_deals(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    PyObject* deals_obj = NULL;
    PyObject* seats_obj = Py_None;
    if (!PyArg_ParseTuple(args, "KO|O", &handle_u, &deals_obj, &seats_obj)) return NULL;

    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || vec->num_envs <= 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid vec_env handle");
        return NULL;
    }

    PyObject* deals_fast = PySequence_Fast(deals_obj, "deal_seeds must be a sequence");
    if (!deals_fast) return NULL;
    if (PySequence_Fast_GET_SIZE(deals_fast) != vec->num_envs) {
        Py_DECREF(deals_fast);
        PyErr_SetString(PyExc_ValueError, "len(deal_seeds) must equal num_envs");
        return NULL;
    }

    PyObject* seats_fast = NULL;
    if (seats_obj != Py_None) {
        seats_fast = PySequence_Fast(seats_obj, "seats must be a sequence or None");
        if (!seats_fast) {
            Py_DECREF(deals_fast);
            return NULL;
        }
        if (PySequence_Fast_GET_SIZE(seats_fast) != vec->num_envs) {
            Py_DECREF(deals_fast);
            Py_DECREF(seats_fast);
            PyErr_SetString(PyExc_ValueError, "len(seats) must equal num_envs");
            return NULL;
        }
    }

    /* Validate all inputs before mutating any lane. */
    uint64_t* deals_arr = (uint64_t*)malloc((size_t)vec->num_envs * sizeof(uint64_t));
    int* seats_arr = (int*)malloc((size_t)vec->num_envs * sizeof(int));
    if (!deals_arr || !seats_arr) {
        free(deals_arr);
        free(seats_arr);
        Py_DECREF(deals_fast);
        Py_XDECREF(seats_fast);
        return PyErr_NoMemory();
    }

    for (int i = 0; i < vec->num_envs; i++) {
        unsigned long long dseed = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(deals_fast, i));
        if (dseed == (unsigned long long)-1 && PyErr_Occurred()) {
            free(deals_arr); free(seats_arr);
            Py_DECREF(deals_fast); Py_XDECREF(seats_fast);
            return NULL;
        }
        deals_arr[i] = (uint64_t)dseed;

        Splendor* env = vec->envs[i];
        int seat = env->fixed_seat;
        if (seats_fast) {
            long s_val = PyLong_AsLong(PySequence_Fast_GET_ITEM(seats_fast, i));
            if (s_val == -1 && PyErr_Occurred()) {
                free(deals_arr); free(seats_arr);
                Py_DECREF(deals_fast); Py_XDECREF(seats_fast);
                return NULL;
            }
            if (s_val != 0 && s_val != 1) {
                free(deals_arr); free(seats_arr);
                Py_DECREF(deals_fast); Py_XDECREF(seats_fast);
                PyErr_Format(PyExc_ValueError, "seats[%d]=%ld must be 0 or 1", i, s_val);
                return NULL;
            }
            seat = (int)s_val;
        } else if (env->seat_mode == SPLENDOR_SEAT_0) {
            seat = 0;
        } else if (env->seat_mode == SPLENDOR_SEAT_1) {
            seat = 1;
        }
        seats_arr[i] = seat;
    }

    Py_DECREF(deals_fast);
    Py_XDECREF(seats_fast);

    for (int i = 0; i < vec->num_envs; i++) {
        Splendor* env = vec->envs[i];
        if (env->rewards) env->rewards[0] = 0.0f;
        if (env->terminals) env->terminals[0] = 0;
        splendor_reset_deal(env, deals_arr[i], seats_arr[i]);
    }

    free(deals_arr);
    free(seats_arr);
    Py_RETURN_NONE;
}

static PyObject* py_vec_get_state(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    int env_id = 0;
    if (!PyArg_ParseTuple(args, "Ki", &handle_u, &env_id)) return NULL;
    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || env_id < 0 || env_id >= vec->num_envs) {
        PyErr_SetString(PyExc_IndexError, "env_id out of range");
        return NULL;
    }
    return splendor_state_to_pydict(vec->envs[env_id]);
}

static PyObject* py_vec_set_state(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    int env_id = 0;
    PyObject* state_dict = NULL;
    if (!PyArg_ParseTuple(args, "KiO", &handle_u, &env_id, &state_dict)) return NULL;
    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || env_id < 0 || env_id >= vec->num_envs) {
        PyErr_SetString(PyExc_IndexError, "env_id out of range");
        return NULL;
    }
    if (splendor_state_from_pydict(vec->envs[env_id], state_dict) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject* py_vec_get_last_info(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    int env_id = 0;
    if (!PyArg_ParseTuple(args, "Ki", &handle_u, &env_id)) return NULL;
    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || env_id < 0 || env_id >= vec->num_envs) {
        PyErr_SetString(PyExc_IndexError, "env_id out of range");
        return NULL;
    }
    return splendor_epinfo_to_pydict(&vec->envs[env_id]->last_info);
}

static PyObject* py_vec_set_trace(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    int env_id = 0;
    int enabled = 0;
    if (!PyArg_ParseTuple(args, "Kip", &handle_u, &env_id, &enabled)) return NULL;
    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || env_id < 0 || env_id >= vec->num_envs) {
        PyErr_SetString(PyExc_IndexError, "env_id out of range");
        return NULL;
    }
    Splendor* env = vec->envs[env_id];
    env->trace_enabled = enabled ? 1 : 0;
    if (env->trace_enabled && !env->trace) {
        env->trace = (SplendorTraceEntry*)calloc(SPLENDOR_TRACE_CAP, sizeof(SplendorTraceEntry));
        if (!env->trace) {
            PyErr_NoMemory();
            return NULL;
        }
    }
    env->trace_len = 0;
    Py_RETURN_NONE;
}

static PyObject* py_vec_get_trace(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    int env_id = 0;
    if (!PyArg_ParseTuple(args, "Ki", &handle_u, &env_id)) return NULL;
    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || env_id < 0 || env_id >= vec->num_envs) {
        PyErr_SetString(PyExc_IndexError, "env_id out of range");
        return NULL;
    }
    Splendor* env = vec->envs[env_id];
    PyObject* lst = PyList_New(env->trace_len);
    if (!lst) return NULL;
    for (int i = 0; i < env->trace_len; i++) {
        const SplendorTraceEntry* e = &env->trace[i];
        PyObject* d = PyDict_New();
        if (!d) { Py_DECREF(lst); return NULL; }
        if (set_item_steal(d, "half_turn", PyLong_FromLong(e->half_turn)) < 0 ||
            set_item_steal(d, "player", PyLong_FromLong(e->player)) < 0 ||
            set_item_steal(d, "phase", PyLong_FromLong(e->phase_before)) < 0 ||
            set_item_steal(d, "action", PyLong_FromLong(e->action)) < 0 ||
            set_item_steal(d, "noble_claimed", PyLong_FromLong(e->noble_claimed)) < 0 ||
            set_item_steal(d, "bank", i8_list(e->bank, 6)) < 0) {
            Py_DECREF(d); Py_DECREF(lst); return NULL;
        }
        PyObject* board = PyList_New(3);
        if (!board) { Py_DECREF(d); Py_DECREF(lst); return NULL; }
        for (int t = 0; t < 3; t++) {
            PyObject* row = i8_list(e->board[t], 4);
            if (!row) { Py_DECREF(board); Py_DECREF(d); Py_DECREF(lst); return NULL; }
            PyList_SET_ITEM(board, t, row);
        }
        if (set_item_steal(d, "board", board) < 0 ||
            set_item_steal(d, "nobles", i8_list(e->nobles, 3)) < 0) {
            Py_DECREF(d); Py_DECREF(lst); return NULL;
        }
        PyObject* players = PyList_New(2);
        if (!players) { Py_DECREF(d); Py_DECREF(lst); return NULL; }
        for (int p = 0; p < 2; p++) {
            PyObject* pd = PyDict_New();
            if (!pd) { Py_DECREF(players); Py_DECREF(d); Py_DECREF(lst); return NULL; }
            if (set_item_steal(pd, "gems", i8_list(e->p_gems[p], 6)) < 0 ||
                set_item_steal(pd, "bonuses", i8_list(e->p_bonuses[p], 5)) < 0 ||
                set_item_steal(pd, "points", PyLong_FromLong(e->p_points[p])) < 0 ||
                set_item_steal(pd, "num_purchased", PyLong_FromLong(e->p_purchased[p])) < 0 ||
                set_item_steal(pd, "reserved", i8_list(e->p_reserved[p], 3)) < 0 ||
                set_item_steal(pd, "reserved_blind", i8_list(e->p_reserved_blind[p], 3)) < 0) {
                Py_DECREF(pd); Py_DECREF(players); Py_DECREF(d); Py_DECREF(lst); return NULL;
            }
            PyList_SET_ITEM(players, p, pd);
        }
        if (set_item_steal(d, "players", players) < 0) {
            Py_DECREF(d); Py_DECREF(lst); return NULL;
        }
        PyList_SET_ITEM(lst, i, d);
    }
    return lst;
}

static PyObject* py_env_reset_deal(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    unsigned long long deal_seed = 0;
    int seat = 0;
    if (!PyArg_ParseTuple(args, "KKi", &handle_u, &deal_seed, &seat)) return NULL;
    Splendor* env = (Splendor*)(uintptr_t)handle_u;
    if (!env) {
        PyErr_SetString(PyExc_ValueError, "Invalid env handle");
        return NULL;
    }
    if (seat != 0 && seat != 1) {
        PyErr_SetString(PyExc_ValueError, "learner_seat must be 0 or 1");
        return NULL;
    }
    if (env->rewards) env->rewards[0] = 0.0f;
    if (env->terminals) env->terminals[0] = 0;
    splendor_reset_deal(env, (uint64_t)deal_seed, seat);
    Py_RETURN_NONE;
}

static PyObject* py_env_get_state(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    if (!PyArg_ParseTuple(args, "K", &handle_u)) return NULL;
    Splendor* env = (Splendor*)(uintptr_t)handle_u;
    if (!env) {
        PyErr_SetString(PyExc_ValueError, "Invalid env handle");
        return NULL;
    }
    return splendor_state_to_pydict(env);
}

static PyObject* py_env_set_state(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    PyObject* state_dict = NULL;
    if (!PyArg_ParseTuple(args, "KO", &handle_u, &state_dict)) return NULL;
    Splendor* env = (Splendor*)(uintptr_t)handle_u;
    if (!env) {
        PyErr_SetString(PyExc_ValueError, "Invalid env handle");
        return NULL;
    }
    if (splendor_state_from_pydict(env, state_dict) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject* py_env_get_last_info(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    if (!PyArg_ParseTuple(args, "K", &handle_u)) return NULL;
    Splendor* env = (Splendor*)(uintptr_t)handle_u;
    if (!env) {
        PyErr_SetString(PyExc_ValueError, "Invalid env handle");
        return NULL;
    }
    return splendor_epinfo_to_pydict(&env->last_info);
}

static PyObject* py_get_cards(PyObject* self, PyObject* args) {
    (void)self; (void)args;
    PyObject* lst = PyList_New(SPLENDOR_NUM_CARDS);
    if (!lst) return NULL;
    for (int i = 0; i < SPLENDOR_NUM_CARDS; i++) {
        const SplendorCard* c = &SPLENDOR_CARDS[i];
        PyObject* d = PyDict_New();
        set_item_steal(d, "id", PyLong_FromLong(c->id));
        set_item_steal(d, "tier", PyLong_FromLong(c->tier));
        set_item_steal(d, "color", PyLong_FromLong(c->color));
        set_item_steal(d, "points", PyLong_FromLong(c->points));
        set_item_steal(d, "cost", u8_list(c->cost, 5));
        PyList_SET_ITEM(lst, i, d);
    }
    return lst;
}

static PyObject* py_get_nobles(PyObject* self, PyObject* args) {
    (void)self; (void)args;
    PyObject* lst = PyList_New(SPLENDOR_NUM_NOBLES);
    if (!lst) return NULL;
    for (int i = 0; i < SPLENDOR_NUM_NOBLES; i++) {
        const SplendorNoble* nb = &SPLENDOR_NOBLES[i];
        PyObject* d = PyDict_New();
        set_item_steal(d, "id", PyLong_FromLong(nb->id));
        set_item_steal(d, "points", PyLong_FromLong(nb->points));
        set_item_steal(d, "req", u8_list(nb->req, 5));
        PyList_SET_ITEM(lst, i, d);
    }
    return lst;
}

/* Pure C throughput benchmark (no Python step overhead). */
static PyObject* py_bench_c(PyObject* self, PyObject* args) {
    (void)self;
    long num_steps = 100000;
    int opponent_id = SPLENDOR_OPP_GREEDY;
    long seed = 42;
    if (!PyArg_ParseTuple(args, "l|il", &num_steps, &opponent_id, &seed)) return NULL;

    Splendor env;
    memset(&env, 0, sizeof(env));
    float obs_buf[SPLENDOR_OBS_DIM];
    int act_buf = 0;
    float rew_buf = 0.0f;
    unsigned char term_buf = 0;

    env.observations = obs_buf;
    env.actions = &act_buf;
    env.rewards = &rew_buf;
    env.terminals = &term_buf;
    env.opponent_type = opponent_id;
    env.seat_mode = SPLENDOR_SEAT_BALANCED;
    env.auto_reset = 1;
    env.fixed_seat = 0;
    env.master_rng = (uint64_t)(uint32_t)seed * 0x9e3779b97f4a7c15ULL + 1ULL;

    uint64_t policy_rng = (uint64_t)(uint32_t)seed ^ 0x123456789abcdefULL;
    c_reset(&env);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    long completed_games = 0;
    long total_half_turns = 0;
    for (long s = 0; s < num_steps; s++) {
        int legal[SPLENDOR_NUM_ACTIONS];
        int cnt = 0;
        for (int a = 0; a < SPLENDOR_NUM_ACTIONS; a++) {
            if (env.legal_mask[a]) legal[cnt++] = a;
        }
        act_buf = (cnt > 0) ? legal[splendor_rng_bound(&policy_rng, (uint32_t)cnt)] : 66;
        c_step(&env);
        if (term_buf) {
            completed_games++;
            total_half_turns += env.last_info.half_turns;
        }
    }
    total_half_turns += env.half_turns;

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;

    PyObject* d = PyDict_New();
    set_item_steal(d, "learner_decisions", PyLong_FromLong(num_steps));
    set_item_steal(d, "transitions", PyLong_FromLong(total_half_turns));
    set_item_steal(d, "completed_games", PyLong_FromLong(completed_games));
    set_item_steal(d, "elapsed_sec", PyFloat_FromDouble(elapsed));
    return d;
}

static PyObject* py_vec_mcts_action(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    int env_id = 0;
    int mcts_sims = SPLENDOR_DEFAULT_MCTS_SIMS;
    PyObject* seed_obj = Py_None;
    if (!PyArg_ParseTuple(args, "Ki|iO", &handle_u, &env_id, &mcts_sims, &seed_obj)) return NULL;
    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || env_id < 0 || env_id >= vec->num_envs) {
        PyErr_SetString(PyExc_IndexError, "env_id out of range");
        return NULL;
    }
    if (mcts_sims < 1 || mcts_sims > 4096) {
        PyErr_SetString(PyExc_ValueError, "mcts_sims must be in [1, 4096]");
        return NULL;
    }
    const Splendor* env = vec->envs[env_id];
    uint64_t local_rng = env->mcts_rng;
    if (seed_obj != Py_None) {
        unsigned long long uv = PyLong_AsUnsignedLongLong(seed_obj);
        if (uv == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
        local_rng = (uint64_t)uv;
    }
    int action = splendor_mcts_bot(env, mcts_sims, &local_rng);
    return PyLong_FromLong(action);
}

static PyObject* py_env_mcts_action(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    int mcts_sims = SPLENDOR_DEFAULT_MCTS_SIMS;
    PyObject* seed_obj = Py_None;
    if (!PyArg_ParseTuple(args, "K|iO", &handle_u, &mcts_sims, &seed_obj)) return NULL;
    Splendor* env = (Splendor*)(uintptr_t)handle_u;
    if (!env) {
        PyErr_SetString(PyExc_ValueError, "Invalid env handle");
        return NULL;
    }
    if (mcts_sims < 1 || mcts_sims > 4096) {
        PyErr_SetString(PyExc_ValueError, "mcts_sims must be in [1, 4096]");
        return NULL;
    }
    uint64_t local_rng = env->mcts_rng;
    if (seed_obj != Py_None) {
        unsigned long long uv = PyLong_AsUnsignedLongLong(seed_obj);
        if (uv == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
        local_rng = (uint64_t)uv;
    }
    int action = splendor_mcts_bot(env, mcts_sims, &local_rng);
    return PyLong_FromLong(action);
}

/* Fast pure-C paired seat-swapped match: MctsBot vs GreedyBot.
 * Each deal_seed is played twice: once with MctsBot as Seat 0 and once as Seat 1. */
static PyObject* py_mcts_vs_greedy_match(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* deals_obj = NULL;
    int mcts_sims = SPLENDOR_DEFAULT_MCTS_SIMS;
    if (!PyArg_ParseTuple(args, "O|i", &deals_obj, &mcts_sims)) return NULL;
    if (mcts_sims < 1 || mcts_sims > 4096) {
        PyErr_SetString(PyExc_ValueError, "mcts_sims must be in [1, 4096]");
        return NULL;
    }

    PyObject* deals_fast = PySequence_Fast(deals_obj, "deal_seeds must be a sequence");
    if (!deals_fast) return NULL;
    Py_ssize_t n_deals = PySequence_Fast_GET_SIZE(deals_fast);

    uint64_t* deals = (uint64_t*)malloc((size_t)(n_deals > 0 ? n_deals : 1) * sizeof(uint64_t));
    if (!deals) {
        Py_DECREF(deals_fast);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n_deals; i++) {
        unsigned long long dseed = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(deals_fast, i));
        if (dseed == (unsigned long long)-1 && PyErr_Occurred()) {
            free(deals);
            Py_DECREF(deals_fast);
            return NULL;
        }
        deals[i] = (uint64_t)dseed;
    }
    Py_DECREF(deals_fast);

    PyObject* per_deal = PyList_New(n_deals);
    if (!per_deal) {
        free(deals);
        return NULL;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    long wins_s0 = 0, draws_s0 = 0, losses_s0 = 0, caps_s0 = 0;
    long wins_s1 = 0, draws_s1 = 0, losses_s1 = 0, caps_s1 = 0;
    long total_half_turns = 0;

    for (Py_ssize_t i = 0; i < n_deals; i++) {
        double deal_scores[2] = {0.0, 0.0};
        for (int mcts_seat = 0; mcts_seat < 2; mcts_seat++) {
            Splendor game;
            memset(&game, 0, sizeof(game));
            float obs_dummy[SPLENDOR_OBS_DIM];
            int act_dummy = 0;
            float rew_dummy = 0.0f;
            unsigned char term_dummy = 0;
            game.observations = obs_dummy;
            game.actions = &act_dummy;
            game.rewards = &rew_dummy;
            game.terminals = &term_dummy;
            /* Set learner_seat = mcts_seat, opponent = GreedyBot, auto_reset = 0 */
            game.opponent_type = SPLENDOR_OPP_GREEDY;
            game.seat_mode = (mcts_seat == 0) ? SPLENDOR_SEAT_0 : SPLENDOR_SEAT_1;
            game.auto_reset = 0;
            game.mcts_sims = mcts_sims;

            splendor_reset_deal(&game, deals[i], mcts_seat);
            while (!game.done) {
                int act = splendor_mcts_bot(&game, mcts_sims, &game.mcts_rng);
                act_dummy = act;
                c_step(&game);
            }

            double sc = game.last_info.win + 0.5 * game.last_info.draw;
            deal_scores[mcts_seat] = sc;
            total_half_turns += game.last_info.half_turns;
            if (mcts_seat == 0) {
                if (game.last_info.win > 0.5f) wins_s0++;
                else if (game.last_info.draw > 0.5f) draws_s0++;
                else losses_s0++;
                if (game.last_info.cap_hit > 0.5f) caps_s0++;
            } else {
                if (game.last_info.win > 0.5f) wins_s1++;
                else if (game.last_info.draw > 0.5f) draws_s1++;
                else losses_s1++;
                if (game.last_info.cap_hit > 0.5f) caps_s1++;
            }
        }
        PyObject* item = PyFloat_FromDouble(0.5 * (deal_scores[0] + deal_scores[1]));
        if (!item) {
            free(deals);
            Py_DECREF(per_deal);
            return NULL;
        }
        PyList_SET_ITEM(per_deal, i, item);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    free(deals);

    long total_games = (long)(n_deals * 2);
    double wr_s0 = (n_deals > 0) ? ((double)wins_s0 + 0.5 * (double)draws_s0) / (double)n_deals : 0.0;
    double wr_s1 = (n_deals > 0) ? ((double)wins_s1 + 0.5 * (double)draws_s1) / (double)n_deals : 0.0;
    double wr = 0.5 * (wr_s0 + wr_s1);
    double cap_rate = (total_games > 0) ? (double)(caps_s0 + caps_s1) / (double)total_games : 0.0;

    PyObject* res = PyDict_New();
    if (!res) { Py_DECREF(per_deal); return NULL; }
    /* Consume per_deal first so error path never leaks its reference. */
    if (set_item_steal(res, "per_deal_scores", per_deal) < 0 ||
        set_item_steal(res, "num_deals", PyLong_FromSsize_t(n_deals)) < 0 ||
        set_item_steal(res, "num_games", PyLong_FromLong(total_games)) < 0 ||
        set_item_steal(res, "mcts_sims", PyLong_FromLong(mcts_sims)) < 0 ||
        set_item_steal(res, "winrate", PyFloat_FromDouble(wr)) < 0 ||
        set_item_steal(res, "winrate_seat0", PyFloat_FromDouble(wr_s0)) < 0 ||
        set_item_steal(res, "winrate_seat1", PyFloat_FromDouble(wr_s1)) < 0 ||
        set_item_steal(res, "cap_rate", PyFloat_FromDouble(cap_rate)) < 0 ||
        set_item_steal(res, "wins_s0", PyLong_FromLong(wins_s0)) < 0 ||
        set_item_steal(res, "draws_s0", PyLong_FromLong(draws_s0)) < 0 ||
        set_item_steal(res, "losses_s0", PyLong_FromLong(losses_s0)) < 0 ||
        set_item_steal(res, "wins_s1", PyLong_FromLong(wins_s1)) < 0 ||
        set_item_steal(res, "draws_s1", PyLong_FromLong(draws_s1)) < 0 ||
        set_item_steal(res, "losses_s1", PyLong_FromLong(losses_s1)) < 0 ||
        set_item_steal(res, "total_half_turns", PyLong_FromLong(total_half_turns)) < 0 ||
        set_item_steal(res, "elapsed_sec", PyFloat_FromDouble(elapsed)) < 0) {
        Py_DECREF(res);
        return NULL;
    }
    return res;
}

/* Fast pure-C paired seat-swapped match between any two built-in bots (opp_a vs opp_b). */
static PyObject* py_bot_vs_bot_match(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* deals_obj = NULL;
    int opp_a = SPLENDOR_OPP_NOBLE;
    int opp_b = SPLENDOR_OPP_GREEDY;
    int mcts_sims = SPLENDOR_DEFAULT_MCTS_SIMS;
    if (!PyArg_ParseTuple(args, "Oii|i", &deals_obj, &opp_a, &opp_b, &mcts_sims)) return NULL;
    if (opp_a < 0 || opp_a > 5 || opp_b < 0 || opp_b > 5) {
        PyErr_SetString(PyExc_ValueError, "opp_a and opp_b must be in [0, 5]");
        return NULL;
    }
    if (mcts_sims < 1 || mcts_sims > 4096) {
        PyErr_SetString(PyExc_ValueError, "mcts_sims must be in [1, 4096]");
        return NULL;
    }

    PyObject* deals_fast = PySequence_Fast(deals_obj, "deal_seeds must be a sequence");
    if (!deals_fast) return NULL;
    Py_ssize_t n_deals = PySequence_Fast_GET_SIZE(deals_fast);

    uint64_t* deals = (uint64_t*)malloc((size_t)(n_deals > 0 ? n_deals : 1) * sizeof(uint64_t));
    if (!deals) {
        Py_DECREF(deals_fast);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n_deals; i++) {
        unsigned long long dseed = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(deals_fast, i));
        if (dseed == (unsigned long long)-1 && PyErr_Occurred()) {
            free(deals);
            Py_DECREF(deals_fast);
            return NULL;
        }
        deals[i] = (uint64_t)dseed;
    }
    Py_DECREF(deals_fast);

    PyObject* per_deal = PyList_New(n_deals);
    if (!per_deal) {
        free(deals);
        return NULL;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    long wins_s0 = 0, draws_s0 = 0, losses_s0 = 0, caps_s0 = 0;
    long wins_s1 = 0, draws_s1 = 0, losses_s1 = 0, caps_s1 = 0;
    long total_half_turns = 0;

    for (Py_ssize_t i = 0; i < n_deals; i++) {
        double deal_scores[2] = {0.0, 0.0};
        for (int a_seat = 0; a_seat < 2; a_seat++) {
            Splendor game;
            memset(&game, 0, sizeof(game));
            float obs_dummy[SPLENDOR_OBS_DIM];
            int act_dummy = 0;
            float rew_dummy = 0.0f;
            unsigned char term_dummy = 0;
            game.observations = obs_dummy;
            game.actions = &act_dummy;
            game.rewards = &rew_dummy;
            game.terminals = &term_dummy;
            game.opponent_type = opp_b;
            game.seat_mode = (a_seat == 0) ? SPLENDOR_SEAT_0 : SPLENDOR_SEAT_1;
            game.auto_reset = 0;
            game.mcts_sims = mcts_sims;

            splendor_reset_deal(&game, deals[i], a_seat);
            while (!game.done) {
                int act = splendor_bot_action_by_type(&game, opp_a);
                act_dummy = act;
                c_step(&game);
            }

            double sc = game.last_info.win + 0.5 * game.last_info.draw;
            deal_scores[a_seat] = sc;
            total_half_turns += game.last_info.half_turns;
            if (a_seat == 0) {
                if (game.last_info.win > 0.5f) wins_s0++;
                else if (game.last_info.draw > 0.5f) draws_s0++;
                else losses_s0++;
                if (game.last_info.cap_hit > 0.5f) caps_s0++;
            } else {
                if (game.last_info.win > 0.5f) wins_s1++;
                else if (game.last_info.draw > 0.5f) draws_s1++;
                else losses_s1++;
                if (game.last_info.cap_hit > 0.5f) caps_s1++;
            }
        }
        PyObject* item = PyFloat_FromDouble(0.5 * (deal_scores[0] + deal_scores[1]));
        if (!item) {
            free(deals);
            Py_DECREF(per_deal);
            return NULL;
        }
        PyList_SET_ITEM(per_deal, i, item);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    free(deals);

    long total_games = (long)(n_deals * 2);
    double wr_s0 = (n_deals > 0) ? ((double)wins_s0 + 0.5 * (double)draws_s0) / (double)n_deals : 0.0;
    double wr_s1 = (n_deals > 0) ? ((double)wins_s1 + 0.5 * (double)draws_s1) / (double)n_deals : 0.0;
    double wr = 0.5 * (wr_s0 + wr_s1);
    double cap_rate = (total_games > 0) ? (double)(caps_s0 + caps_s1) / (double)total_games : 0.0;

    PyObject* res = PyDict_New();
    if (!res) { Py_DECREF(per_deal); return NULL; }
    if (set_item_steal(res, "per_deal_scores", per_deal) < 0 ||
        set_item_steal(res, "num_deals", PyLong_FromSsize_t(n_deals)) < 0 ||
        set_item_steal(res, "num_games", PyLong_FromLong(total_games)) < 0 ||
        set_item_steal(res, "winrate", PyFloat_FromDouble(wr)) < 0 ||
        set_item_steal(res, "winrate_seat0", PyFloat_FromDouble(wr_s0)) < 0 ||
        set_item_steal(res, "winrate_seat1", PyFloat_FromDouble(wr_s1)) < 0 ||
        set_item_steal(res, "cap_rate", PyFloat_FromDouble(cap_rate)) < 0 ||
        set_item_steal(res, "wins_s0", PyLong_FromLong(wins_s0)) < 0 ||
        set_item_steal(res, "draws_s0", PyLong_FromLong(draws_s0)) < 0 ||
        set_item_steal(res, "losses_s0", PyLong_FromLong(losses_s0)) < 0 ||
        set_item_steal(res, "wins_s1", PyLong_FromLong(wins_s1)) < 0 ||
        set_item_steal(res, "draws_s1", PyLong_FromLong(draws_s1)) < 0 ||
        set_item_steal(res, "losses_s1", PyLong_FromLong(losses_s1)) < 0 ||
        set_item_steal(res, "total_half_turns", PyLong_FromLong(total_half_turns)) < 0 ||
        set_item_steal(res, "elapsed_sec", PyFloat_FromDouble(elapsed)) < 0) {
        Py_DECREF(res);
        return NULL;
    }
    return res;
}

static PyObject* py_vec_step_masked(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    PyObject* mask_obj = NULL;
    if (!PyArg_ParseTuple(args, "KO", &handle_u, &mask_obj)) return NULL;
    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || vec->num_envs <= 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid vec_env handle");
        return NULL;
    }

    PyArrayObject* mask_arr = (PyArrayObject*)PyArray_FROM_OTF(mask_obj, NPY_UINT8, NPY_ARRAY_C_CONTIGUOUS);
    if (!mask_arr) return NULL;
    if (PyArray_NDIM(mask_arr) != 1 || PyArray_DIM(mask_arr, 0) != vec->num_envs) {
        Py_DECREF(mask_arr);
        PyErr_SetString(PyExc_ValueError, "active_mask must be 1D of length num_envs");
        return NULL;
    }

    const uint8_t* mask = (const uint8_t*)PyArray_DATA(mask_arr);
    for (int i = 0; i < vec->num_envs; i++) {
        if (mask[i]) {
            c_step(vec->envs[i]);
        }
    }
    Py_DECREF(mask_arr);
    Py_RETURN_NONE;
}

static PyObject* py_vec_get_turn_info(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    if (!PyArg_ParseTuple(args, "K", &handle_u)) return NULL;
    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || vec->num_envs <= 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid vec_env handle");
        return NULL;
    }

    npy_intp dims[1] = { vec->num_envs };
    PyObject* cur_arr = PyArray_SimpleNew(1, dims, NPY_INT32);
    PyObject* seat_arr = PyArray_SimpleNew(1, dims, NPY_INT32);
    PyObject* done_arr = PyArray_SimpleNew(1, dims, NPY_UINT8);
    if (!cur_arr || !seat_arr || !done_arr) {
        Py_XDECREF(cur_arr);
        Py_XDECREF(seat_arr);
        Py_XDECREF(done_arr);
        return NULL;
    }

    int32_t* cur_data = (int32_t*)PyArray_DATA((PyArrayObject*)cur_arr);
    int32_t* seat_data = (int32_t*)PyArray_DATA((PyArrayObject*)seat_arr);
    uint8_t* done_data = (uint8_t*)PyArray_DATA((PyArrayObject*)done_arr);
    for (int i = 0; i < vec->num_envs; i++) {
        const Splendor* env = vec->envs[i];
        cur_data[i] = (int32_t)env->current_player;
        seat_data[i] = (int32_t)env->learner_seat;
        done_data[i] = (uint8_t)(env->done ? 1 : 0);
    }

    PyObject* tup = PyTuple_New(3);
    if (!tup) {
        Py_DECREF(cur_arr);
        Py_DECREF(seat_arr);
        Py_DECREF(done_arr);
        return NULL;
    }
    PyTuple_SET_ITEM(tup, 0, cur_arr);
    PyTuple_SET_ITEM(tup, 1, seat_arr);
    PyTuple_SET_ITEM(tup, 2, done_arr);
    return tup;
}

static PyObject* py_vec_reset_lanes(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long handle_u = 0;
    PyObject* mask_obj = NULL;
    PyObject* deals_obj = Py_None;
    PyObject* seats_obj = Py_None;
    if (!PyArg_ParseTuple(args, "KO|OO", &handle_u, &mask_obj, &deals_obj, &seats_obj)) return NULL;
    VecEnv* vec = (VecEnv*)(uintptr_t)handle_u;
    if (!vec || vec->num_envs <= 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid vec_env handle");
        return NULL;
    }

    PyArrayObject* mask_arr = (PyArrayObject*)PyArray_FROM_OTF(mask_obj, NPY_UINT8, NPY_ARRAY_C_CONTIGUOUS);
    if (!mask_arr) return NULL;
    if (PyArray_NDIM(mask_arr) != 1 || PyArray_DIM(mask_arr, 0) != vec->num_envs) {
        Py_DECREF(mask_arr);
        PyErr_SetString(PyExc_ValueError, "reset_mask must be 1D of length num_envs");
        return NULL;
    }

    PyObject* deals_fast = NULL;
    PyObject* seats_fast = NULL;
    uint64_t* deals_vals = NULL;
    int* seats_vals = NULL;

    if (deals_obj != Py_None) {
        deals_fast = PySequence_Fast(deals_obj, "deal_seeds must be a sequence or None");
        if (!deals_fast) { Py_DECREF(mask_arr); return NULL; }
        if (PySequence_Fast_GET_SIZE(deals_fast) != vec->num_envs) {
            Py_DECREF(deals_fast); Py_DECREF(mask_arr);
            PyErr_SetString(PyExc_ValueError, "len(deal_seeds) must equal num_envs");
            return NULL;
        }
        deals_vals = (uint64_t*)malloc((size_t)vec->num_envs * sizeof(uint64_t));
        if (!deals_vals) { Py_DECREF(deals_fast); Py_DECREF(mask_arr); return PyErr_NoMemory(); }
    }

    if (seats_obj != Py_None) {
        seats_fast = PySequence_Fast(seats_obj, "seats must be a sequence or None");
        if (!seats_fast) {
            free(deals_vals); Py_XDECREF(deals_fast); Py_DECREF(mask_arr);
            return NULL;
        }
        if (PySequence_Fast_GET_SIZE(seats_fast) != vec->num_envs) {
            free(deals_vals); Py_DECREF(seats_fast); Py_XDECREF(deals_fast); Py_DECREF(mask_arr);
            PyErr_SetString(PyExc_ValueError, "len(seats) must equal num_envs");
            return NULL;
        }
        seats_vals = (int*)malloc((size_t)vec->num_envs * sizeof(int));
        if (!seats_vals) {
            free(deals_vals); Py_DECREF(seats_fast); Py_XDECREF(deals_fast); Py_DECREF(mask_arr);
            return PyErr_NoMemory();
        }
    }

    const uint8_t* mask = (const uint8_t*)PyArray_DATA(mask_arr);
    /* Validate all active entries before mutating any lane */
    for (int i = 0; i < vec->num_envs; i++) {
        if (!mask[i]) continue;
        if (deals_fast) {
            unsigned long long uv = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(deals_fast, i));
            if (uv == (unsigned long long)-1 && PyErr_Occurred()) {
                free(deals_vals); free(seats_vals);
                Py_XDECREF(deals_fast); Py_XDECREF(seats_fast); Py_DECREF(mask_arr);
                return NULL;
            }
            deals_vals[i] = (uint64_t)uv;
        }
        if (seats_fast) {
            long sv = PyLong_AsLong(PySequence_Fast_GET_ITEM(seats_fast, i));
            if (sv == -1 && PyErr_Occurred()) {
                free(deals_vals); free(seats_vals);
                Py_XDECREF(deals_fast); Py_XDECREF(seats_fast); Py_DECREF(mask_arr);
                return NULL;
            }
            if (sv != 0 && sv != 1) {
                free(deals_vals); free(seats_vals);
                Py_XDECREF(deals_fast); Py_XDECREF(seats_fast); Py_DECREF(mask_arr);
                PyErr_Format(PyExc_ValueError, "seats[%d]=%ld must be 0 or 1", i, sv);
                return NULL;
            }
            seats_vals[i] = (int)sv;
        }
    }

    for (int i = 0; i < vec->num_envs; i++) {
        if (!mask[i]) continue;
        Splendor* env = vec->envs[i];
        if (env->rewards) env->rewards[0] = 0.0f;
        if (env->terminals) env->terminals[0] = 0;
        if (deals_vals) {
            int seat = env->fixed_seat;
            if (seats_vals) seat = seats_vals[i];
            else if (env->seat_mode == SPLENDOR_SEAT_0) seat = 0;
            else if (env->seat_mode == SPLENDOR_SEAT_1) seat = 1;
            splendor_reset_deal(env, deals_vals[i], seat);
        } else {
            uint64_t next_deal = splendor_rng_next(&env->master_rng);
            int seat = env->fixed_seat;
            if (seats_vals) seat = seats_vals[i];
            else if (env->seat_mode == SPLENDOR_SEAT_0) seat = 0;
            else if (env->seat_mode == SPLENDOR_SEAT_1) seat = 1;
            splendor_reset_deal(env, next_deal, seat);
        }
    }

    free(deals_vals);
    free(seats_vals);
    Py_XDECREF(deals_fast);
    Py_XDECREF(seats_fast);
    Py_DECREF(mask_arr);
    Py_RETURN_NONE;
}

/* --- Batched SO-ISMCTS PUCT Python Bindings --- */

static PyObject* py_puct_create(PyObject* self, PyObject* args) {
    (void)self;
    int num_envs = 0;
    int max_sims = 0;
    if (!PyArg_ParseTuple(args, "ii", &num_envs, &max_sims)) return NULL;
    if (num_envs < 1 || num_envs > 4096) {
        PyErr_SetString(PyExc_ValueError, "num_envs must be in [1, 4096]");
        return NULL;
    }
    if (max_sims < 1 || max_sims > 4096) {
        PyErr_SetString(PyExc_ValueError, "max_sims must be in [1, 4096]");
        return NULL;
    }

    SplendorPuctBatch* batch = (SplendorPuctBatch*)calloc(1, sizeof(SplendorPuctBatch));
    if (!batch) return PyErr_NoMemory();
    batch->num_envs = num_envs;
    batch->max_sims = max_sims;
    batch->lanes = (SplendorPuctLane*)calloc((size_t)num_envs, sizeof(SplendorPuctLane));
    if (!batch->lanes) {
        free(batch);
        return PyErr_NoMemory();
    }

    int max_nodes = max_sims + 1;
    for (int i = 0; i < num_envs; i++) {
        batch->lanes[i].nodes = (SplendorMctsNode*)malloc((size_t)max_nodes * sizeof(SplendorMctsNode));
        if (!batch->lanes[i].nodes) {
            for (int j = 0; j < i; j++) free(batch->lanes[j].nodes);
            free(batch->lanes);
            free(batch);
            return PyErr_NoMemory();
        }
        batch->lanes[i].max_nodes = max_nodes;
    }

    return PyLong_FromVoidPtr(batch);
}

static PyObject* py_puct_begin(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long puct_u = 0;
    unsigned long long vec_u = 0;
    PyObject* mask_obj = NULL;
    int sims = 0;
    float c_puct = 1.5f;
    PyObject* seeds_obj = NULL;
    if (!PyArg_ParseTuple(args, "KKOifO", &puct_u, &vec_u, &mask_obj, &sims, &c_puct, &seeds_obj)) return NULL;

    SplendorPuctBatch* batch = (SplendorPuctBatch*)(uintptr_t)puct_u;
    VecEnv* vec = (VecEnv*)(uintptr_t)vec_u;
    if (!batch || !vec || vec->num_envs != batch->num_envs) {
        PyErr_SetString(PyExc_ValueError, "Invalid handle or num_envs mismatch");
        return NULL;
    }
    if (sims < 1 || sims > batch->max_sims) {
        PyErr_Format(PyExc_ValueError, "sims=%d must be in [1, %d]", sims, batch->max_sims);
        return NULL;
    }
    if (!isfinite(c_puct) || c_puct < 0.0f) {
        PyErr_SetString(PyExc_ValueError, "c_puct must be finite and >= 0");
        return NULL;
    }

    PyArrayObject* mask_arr = (PyArrayObject*)PyArray_FROM_OTF(mask_obj, NPY_UINT8, NPY_ARRAY_C_CONTIGUOUS);
    if (!mask_arr) return NULL;
    if (PyArray_NDIM(mask_arr) != 1 || PyArray_DIM(mask_arr, 0) != batch->num_envs) {
        Py_DECREF(mask_arr);
        PyErr_SetString(PyExc_ValueError, "active_mask must be 1D of length num_envs");
        return NULL;
    }

    PyArrayObject* seeds_arr = (PyArrayObject*)PyArray_FROM_OTF(seeds_obj, NPY_UINT64, NPY_ARRAY_C_CONTIGUOUS);
    if (!seeds_arr) {
        Py_DECREF(mask_arr);
        return NULL;
    }
    if (PyArray_NDIM(seeds_arr) != 1 || PyArray_DIM(seeds_arr, 0) != batch->num_envs) {
        Py_DECREF(seeds_arr);
        Py_DECREF(mask_arr);
        PyErr_SetString(PyExc_ValueError, "seeds must be 1D uint64 of length num_envs");
        return NULL;
    }

    const uint8_t* mask = (const uint8_t*)PyArray_DATA(mask_arr);
    const uint64_t* seeds = (const uint64_t*)PyArray_DATA(seeds_arr);
    for (int i = 0; i < batch->num_envs; i++) {
        SplendorPuctLane* lane = &batch->lanes[i];
        lane->active = 0;
        lane->need_eval = 0;
        lane->num_nodes = 0;
        lane->path_len = 0;
        if (mask[i]) {
            splendor_puct_lane_begin(lane, vec->envs[i], c_puct, seeds[i]);
        }
    }

    Py_DECREF(seeds_arr);
    Py_DECREF(mask_arr);
    Py_RETURN_NONE;
}

static PyObject* py_puct_select_leaves(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long puct_u = 0;
    unsigned long long vec_u = 0;
    PyObject* obs_obj = NULL;
    PyObject* need_obj = NULL;
    if (!PyArg_ParseTuple(args, "KKOO", &puct_u, &vec_u, &obs_obj, &need_obj)) return NULL;

    SplendorPuctBatch* batch = (SplendorPuctBatch*)(uintptr_t)puct_u;
    VecEnv* vec = (VecEnv*)(uintptr_t)vec_u;
    if (!batch || !vec || vec->num_envs != batch->num_envs) {
        PyErr_SetString(PyExc_ValueError, "Invalid handle or num_envs mismatch");
        return NULL;
    }

    if (!PyArray_Check(obs_obj) || !PyArray_Check(need_obj)) {
        PyErr_SetString(PyExc_TypeError, "obs_out and need_eval must be NumPy arrays");
        return NULL;
    }
    PyArrayObject* obs_arr = (PyArrayObject*)obs_obj;
    PyArrayObject* need_arr = (PyArrayObject*)need_obj;
    if (!PyArray_ISCONTIGUOUS(obs_arr) || PyArray_TYPE(obs_arr) != NPY_FLOAT32 ||
        PyArray_NDIM(obs_arr) != 2 || PyArray_DIM(obs_arr, 0) != batch->num_envs ||
        PyArray_DIM(obs_arr, 1) != SPLENDOR_OBS_DIM) {
        PyErr_Format(PyExc_ValueError, "obs_out must be contiguous float32 of shape (num_envs, %d)", SPLENDOR_OBS_DIM);
        return NULL;
    }
    if (!PyArray_ISCONTIGUOUS(need_arr) || PyArray_TYPE(need_arr) != NPY_UINT8 ||
        PyArray_NDIM(need_arr) != 1 || PyArray_DIM(need_arr, 0) != batch->num_envs) {
        PyErr_SetString(PyExc_ValueError, "need_eval must be contiguous uint8 of shape (num_envs,)");
        return NULL;
    }

    float* obs_data = (float*)PyArray_DATA(obs_arr);
    uint8_t* need_data = (uint8_t*)PyArray_DATA(need_arr);
    int eval_count = 0;
    for (int i = 0; i < batch->num_envs; i++) {
        splendor_puct_lane_select(
            &batch->lanes[i],
            vec->envs[i],
            obs_data + (size_t)i * SPLENDOR_OBS_DIM,
            &need_data[i]
        );
        if (need_data[i]) eval_count++;
    }
    return PyLong_FromLong(eval_count);
}

static PyObject* py_puct_backup(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long puct_u = 0;
    PyObject* priors_obj = NULL;
    PyObject* values_obj = NULL;
    if (!PyArg_ParseTuple(args, "KOO", &puct_u, &priors_obj, &values_obj)) return NULL;

    SplendorPuctBatch* batch = (SplendorPuctBatch*)(uintptr_t)puct_u;
    if (!batch) {
        PyErr_SetString(PyExc_ValueError, "Invalid puct handle");
        return NULL;
    }

    PyArrayObject* priors_arr = (PyArrayObject*)PyArray_FROM_OTF(priors_obj, NPY_FLOAT32, NPY_ARRAY_C_CONTIGUOUS);
    if (!priors_arr) return NULL;
    if (PyArray_NDIM(priors_arr) != 2 || PyArray_DIM(priors_arr, 0) != batch->num_envs ||
        PyArray_DIM(priors_arr, 1) != SPLENDOR_NUM_ACTIONS) {
        Py_DECREF(priors_arr);
        PyErr_Format(PyExc_ValueError, "priors must be float32 of shape (num_envs, %d)", SPLENDOR_NUM_ACTIONS);
        return NULL;
    }

    PyArrayObject* values_arr = (PyArrayObject*)PyArray_FROM_OTF(values_obj, NPY_FLOAT32, NPY_ARRAY_C_CONTIGUOUS);
    if (!values_arr) {
        Py_DECREF(priors_arr);
        return NULL;
    }
    if (PyArray_NDIM(values_arr) != 1 || PyArray_DIM(values_arr, 0) != batch->num_envs) {
        Py_DECREF(values_arr);
        Py_DECREF(priors_arr);
        PyErr_SetString(PyExc_ValueError, "values must be 1D float32 of shape (num_envs,)");
        return NULL;
    }

    const float* priors_data = (const float*)PyArray_DATA(priors_arr);
    const float* values_data = (const float*)PyArray_DATA(values_arr);
    for (int i = 0; i < batch->num_envs; i++) {
        splendor_puct_lane_backup(
            &batch->lanes[i],
            priors_data + (size_t)i * SPLENDOR_NUM_ACTIONS,
            values_data[i]
        );
    }

    Py_DECREF(values_arr);
    Py_DECREF(priors_arr);
    Py_RETURN_NONE;
}

static PyObject* py_puct_best_actions(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long puct_u = 0;
    PyObject* act_obj = NULL;
    if (!PyArg_ParseTuple(args, "KO", &puct_u, &act_obj)) return NULL;

    SplendorPuctBatch* batch = (SplendorPuctBatch*)(uintptr_t)puct_u;
    if (!batch) {
        PyErr_SetString(PyExc_ValueError, "Invalid puct handle");
        return NULL;
    }
    if (!PyArray_Check(act_obj)) {
        PyErr_SetString(PyExc_TypeError, "actions_out must be a NumPy array");
        return NULL;
    }
    PyArrayObject* act_arr = (PyArrayObject*)act_obj;
    if (!PyArray_ISCONTIGUOUS(act_arr) || PyArray_TYPE(act_arr) != NPY_INT32 ||
        PyArray_NDIM(act_arr) != 1 || PyArray_DIM(act_arr, 0) != batch->num_envs) {
        PyErr_SetString(PyExc_ValueError, "actions_out must be contiguous int32 of shape (num_envs,)");
        return NULL;
    }

    int32_t* act_data = (int32_t*)PyArray_DATA(act_arr);
    for (int i = 0; i < batch->num_envs; i++) {
        if (batch->lanes[i].active) {
            act_data[i] = (int32_t)splendor_puct_lane_best_action(&batch->lanes[i]);
        }
    }
    Py_RETURN_NONE;
}

static PyObject* py_puct_root_policy(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long puct_u = 0;
    PyObject* pol_obj = NULL;
    float temperature = 1.0f;
    if (!PyArg_ParseTuple(args, "KO|f", &puct_u, &pol_obj, &temperature)) return NULL;

    SplendorPuctBatch* batch = (SplendorPuctBatch*)(uintptr_t)puct_u;
    if (!batch) {
        PyErr_SetString(PyExc_ValueError, "Invalid puct handle");
        return NULL;
    }
    if (!isfinite(temperature) || temperature < 0.0f) {
        PyErr_SetString(PyExc_ValueError, "temperature must be finite and >= 0");
        return NULL;
    }
    if (!PyArray_Check(pol_obj)) {
        PyErr_SetString(PyExc_TypeError, "policy_out must be a NumPy array");
        return NULL;
    }
    PyArrayObject* pol_arr = (PyArrayObject*)pol_obj;
    if (!PyArray_ISCONTIGUOUS(pol_arr) || PyArray_TYPE(pol_arr) != NPY_FLOAT32 ||
        PyArray_NDIM(pol_arr) != 2 || PyArray_DIM(pol_arr, 0) != batch->num_envs ||
        PyArray_DIM(pol_arr, 1) != SPLENDOR_NUM_ACTIONS) {
        PyErr_Format(PyExc_ValueError, "policy_out must be contiguous float32 of shape (num_envs, %d)", SPLENDOR_NUM_ACTIONS);
        return NULL;
    }

    float* pol_data = (float*)PyArray_DATA(pol_arr);
    for (int i = 0; i < batch->num_envs; i++) {
        splendor_puct_lane_root_policy(
            &batch->lanes[i],
            pol_data + (size_t)i * SPLENDOR_NUM_ACTIONS,
            temperature
        );
    }
    Py_RETURN_NONE;
}

static PyObject* py_puct_root_values(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long puct_u = 0;
    PyObject* val_obj = NULL;
    PyObject* vis_obj = Py_None;
    if (!PyArg_ParseTuple(args, "KO|O", &puct_u, &val_obj, &vis_obj)) return NULL;

    SplendorPuctBatch* batch = (SplendorPuctBatch*)(uintptr_t)puct_u;
    if (!batch) {
        PyErr_SetString(PyExc_ValueError, "Invalid puct handle");
        return NULL;
    }
    if (!PyArray_Check(val_obj)) {
        PyErr_SetString(PyExc_TypeError, "values_out must be a NumPy array");
        return NULL;
    }
    PyArrayObject* val_arr = (PyArrayObject*)val_obj;
    if (!PyArray_ISCONTIGUOUS(val_arr) || PyArray_TYPE(val_arr) != NPY_FLOAT32 ||
        PyArray_NDIM(val_arr) != 1 || PyArray_DIM(val_arr, 0) != batch->num_envs) {
        PyErr_SetString(PyExc_ValueError, "values_out must be contiguous float32 of shape (num_envs,)");
        return NULL;
    }

    int32_t* vis_data = NULL;
    if (vis_obj != Py_None) {
        if (!PyArray_Check(vis_obj)) {
            PyErr_SetString(PyExc_TypeError, "visits_out must be a NumPy array or None");
            return NULL;
        }
        PyArrayObject* vis_arr = (PyArrayObject*)vis_obj;
        if (!PyArray_ISCONTIGUOUS(vis_arr) || PyArray_TYPE(vis_arr) != NPY_INT32 ||
            PyArray_NDIM(vis_arr) != 1 || PyArray_DIM(vis_arr, 0) != batch->num_envs) {
            PyErr_SetString(PyExc_ValueError, "visits_out must be contiguous int32 of shape (num_envs,)");
            return NULL;
        }
        vis_data = (int32_t*)PyArray_DATA(vis_arr);
    }

    float* val_data = (float*)PyArray_DATA(val_arr);
    for (int i = 0; i < batch->num_envs; i++) {
        int32_t v = 0;
        splendor_puct_lane_root_value(&batch->lanes[i], &val_data[i], &v);
        if (vis_data) vis_data[i] = v;
    }
    Py_RETURN_NONE;
}

static PyObject* py_puct_destroy(PyObject* self, PyObject* args) {
    (void)self;
    unsigned long long puct_u = 0;
    if (!PyArg_ParseTuple(args, "K", &puct_u)) return NULL;
    SplendorPuctBatch* batch = (SplendorPuctBatch*)(uintptr_t)puct_u;
    if (batch) {
        if (batch->lanes) {
            for (int i = 0; i < batch->num_envs; i++) {
                free(batch->lanes[i].nodes);
            }
            free(batch->lanes);
        }
        free(batch);
    }
    Py_RETURN_NONE;
}

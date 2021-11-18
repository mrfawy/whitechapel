import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";
import {
  setCurrentState,
  START_MOVE_STATE,
  PLACE_KILL_STATE,
} from "../fsm/FSMSlice";
export const reset = createAsyncThunk(
  "game/reset",
  async (input, { dispatch, getState }) => {
    const res = await fetch(serverUrl + "/reset").then((res) => res.json());
    dispatch(setCurrentState(START_MOVE_STATE));
    return res;
  }
);

export const startMove = createAsyncThunk(
  "start/move",
  async (moveId, { dispatch, getState }) => {
    const res = await fetch(serverUrl + "/start/" + moveId).then((res) =>
      res.json()
    );
    dispatch(setCurrentState(PLACE_KILL_STATE));
    return res;
  }
);

export const placePolice = createAsyncThunk(
  "police/place",
  async ({ policeId, spotId }, { dispatch, getState }) => {
    const res = await fetch(
      serverUrl + "/police/place/" + policeId + "/" + spotId
    ).then((res) => res.json());
    return res;
  }
);
export const advanceNight = createAsyncThunk(
  "night/advance",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/night/advance").then((res) => res.json());
  }
);
export const moveNormal = createAsyncThunk(
  "move/normal",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/next/normal").then((res) => res.json());
  }
);

export const moveAlley = createAsyncThunk(
  "move/alley",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/next/alley").then((res) => res.json());
  }
);
export const moveCoach = createAsyncThunk(
  "move/coach",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/next/coach").then((res) => res.json());
  }
);
export const addKill = createAsyncThunk(
  "kill/add",
  async ({ spot }, { dispatch, getState }) => {
    return fetch(serverUrl + "/kill/" + spot).then((res) => res.json());
  }
);

export const searchEmptySpot = createAsyncThunk(
  "search/empty",
  async ({ spot }, { dispatch, getState }) => {
    return fetch(serverUrl + "/search/empty/" + spot).then((res) => res.json());
  }
);

export const searchClueSpot = createAsyncThunk(
  "search/clue",
  async ({ spot }, { dispatch, getState }) => {
    const res = await fetch(serverUrl + "/search/clue/" + spot).then((res) =>
      res.json()
    );

    return res;
  }
);

export const gameSlice = createSlice({
  name: "game",
  initialState: {
    gameState: null,
    currentPoliceIdx: null,
    highlightedSpots: null,
    highlightedCrossings: null,
    highlightedEdges: null, // list of list [["s","t"],..]
    isJackTurn: false,
    status: null,
  },
  reducers: {
    setCurrentPoliceIdx: (state, { type, payload }) => {
      state.currentPoliceIdx = payload;
    },
    setHighlightedSpots: (state, { type, payload }) => {
      state.highlightedSpots = payload;
    },
    setHighlightedCrossings: (state, { type, payload }) => {
      state.highlightedCrossings = payload;
    },
    setHighlightedEdges: (state, { type, payload }) => {
      state.highlightedEdges = payload;
    },
    setIsJackTurn: (state, { type, payload }) => {
      state.isJackTurn = payload;
    },
  },
  extraReducers: {
    [reset.fulfilled]: (state, { type, payload }) => {
      state.gameState = payload;
      state.status = "success";
    },
    [startMove.fulfilled]: (state, { type, payload }) => {
      state.gameState = payload;
      state.status = "success";
    },
    [placePolice.fulfilled]: (state, { type, payload }) => {
      state.gameState = payload;
      state.status = "success";
    },
    [moveNormal.fulfilled]: (state, { type, payload }) => {
      state.gameState = payload;
      state.status = "success";
    },
    [moveAlley.fulfilled]: (state, { type, payload }) => {
      state.gameState = payload;
      state.status = "success";
    },
    [moveCoach.fulfilled]: (state, { type, payload }) => {
      state.gameState = payload;
      state.status = "success";
    },
    [addKill.fulfilled]: (state, { type, payload }) => {
      state.gameState = payload;
      state.status = "success";
    },
    [searchEmptySpot.fulfilled]: (state, { type, payload }) => {
      state.gameState = payload;
      state.status = "success";
    },
    [searchClueSpot.fulfilled]: (state, { type, payload }) => {
      state.gameState = payload;
      state.status = "success";
    },

    [advanceNight.fulfilled]: (state, { type, payload }) => {
      state.gameState = payload;
      state.status = "success";
    },
  },
});

export const {
  setCurrentPoliceIdx,
  setHighlightedCrossings,
  setHighlightedSpots,
  setHighlightedEdges,
  setIsJackTurn,
} = gameSlice.actions;
export default gameSlice.reducer;

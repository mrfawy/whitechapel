import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";
import { setCurrentState, PLACE_KILL_STATE } from "../fsm/FSMSlice";

export const startMove = createAsyncThunk(
  "start/move",
  async (moveId, { dispatch, getState }) => {
    const res = await fetch(serverUrl + "/start/" + moveId).then((res) =>
      res.json()
    );
    return res;
  }
);

export const gameSlice = createSlice({
  name: "game",
  initialState: {
    roomId: "123",
    gameState: null,
    currentPoliceIdx: null,
    highlightedSpots: null,
    highlightedCrossings: null,
    highlightedEdges: null, // list of list [["s","t"],..]
    isJackTurn: true,
    status: null,
    socket: null,
  },
  reducers: {
    setGameState: (state, { type, payload }) => {
      state.gameState = payload;
    },
    setSocket: (state, { type, payload }) => {
      state.socket = payload;
    },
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
  extraReducers: {},
});

export const {
  setCurrentPoliceIdx,
  setHighlightedCrossings,
  setHighlightedSpots,
  setHighlightedEdges,
  setIsJackTurn,
  setSocket,
  setGameState,
} = gameSlice.actions;
export default gameSlice.reducer;

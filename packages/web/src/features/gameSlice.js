import { createSlice } from "@reduxjs/toolkit";

export const gameSlice = createSlice({
  name: "game",
  initialState: {
    roomId: "123",
    gameState: null,
    socket: null,
  },
  reducers: {
    setGameState: (state, { type, payload }) => {
      state.gameState = payload;
    },
    setSocket: (state, { type, payload }) => {
      state.socket = payload;
    },
  },
  extraReducers: {},
});

export const { setSocket, setGameState } = gameSlice.actions;
export default gameSlice.reducer;

import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";

export const candidateSlice = createSlice({
  name: "candidate",
  initialState: {
    data: null,
    status: null,
  },
  reducers: {
    setCandidate: (state, { type, payload }) => {
      state.data = payload;
    },
  },
  extraReducers: {},
});

export const { setCandidate } = candidateSlice.actions;

export default candidateSlice.reducer;

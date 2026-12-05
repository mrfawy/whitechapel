import { createSlice } from "@reduxjs/toolkit";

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

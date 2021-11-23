import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";
export const degreeSlice = createSlice({
  name: "degree",
  initialState: {
    data: null,
    status: null,
  },
  reducers: {
    setDegree: (state, { type, payload }) => {
      state.data = payload;
    },
  },
  extraReducers: {},
});

export const { setDegree } = degreeSlice.actions;
export default degreeSlice.reducer;

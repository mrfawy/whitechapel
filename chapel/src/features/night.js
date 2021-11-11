import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";

export const nightSlice = createSlice({
  name: "night",
  initialState: {
    value: { label: 1, numKills: 4 },
  },
  reducers: {
    incrementNight: (state, action) => {
      state.value.label = state.value.label + 1;
      state.value.numKills = state.value.numKills + 1;
    },
  },
});

export const actions = nightSlice.actions;

export default nightSlice.reducer;

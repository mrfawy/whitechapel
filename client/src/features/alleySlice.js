import { createSlice } from "@reduxjs/toolkit";

export const alleySlice = createSlice({
  name: "alley",
  initialState: {
    data: null,
    status: null,
  },
  reducers: {
    setAlley: (state, { type, payload }) => {
      state.data = payload;
    },
  },
  extraReducers: {},
});

export const { setAlley } = alleySlice.actions;
export default alleySlice.reducer;

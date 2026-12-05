import { createSlice } from "@reduxjs/toolkit";

export const mincutSlice = createSlice({
  name: "mincut",
  initialState: {
    data: null,
    status: null,
  },
  reducers: {
    setMincut: (state, { type, payload }) => {
      state.data = payload;
    },
  },
});

export const { setMincut } = mincutSlice.actions;
export default mincutSlice.reducer;

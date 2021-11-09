import { createSlice } from "@reduxjs/toolkit";

candidateSlice = createSlice({
  name: "candidate",
  initialState: {
    value: { n2: 100, n19: 200 },
  },
  reducers: {
    testAction: (state, action) => {},
  },
});

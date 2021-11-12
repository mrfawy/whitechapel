//store status flags to enable/disable different board overlays

import { createSlice } from "@reduxjs/toolkit";

export const overlaySlice = createSlice({
  name: "overlay",
  initialState: {
    candidateEnabled: false,
    pathEnabled: false,
    clueEnabled: false,
    degreeEnabled: false,
  },
  reducers: {
    toggleCandidate: (state, action) => {
      state.candidateEnabled = !state.candidateEnabled;
    },
    togglePath: (state, action) => {
      state.pathEnabled = !state.pathEnabled;
    },
    toggleClue: (state, action) => {
      state.clueEnabled = !state.clueEnabled;
    },
    toggleDegree: (state, action) => {
      state.degreeEnabled = !state.degreeEnabled;
    },
  },
});

export const actions = overlaySlice.actions;

export default overlaySlice.reducer;

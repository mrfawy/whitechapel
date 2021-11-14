//store status flags to enable/disable different board overlays

import { createSlice } from "@reduxjs/toolkit";

export const overlaySlice = createSlice({
  name: "overlay",
  initialState: {
    candidateEnabled: true,
    alleyEnabled: false,
    pathEnabled: false,
    clueEnabled: true,
    degreeEnabled: false,
    policeEnabled: true,
  },
  reducers: {
    toggleCandidate: (state, action) => {
      state.candidateEnabled = !state.candidateEnabled;
    },
    toggleAlley: (state, action) => {
      state.alleyEnabled = !state.alleyEnabled;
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

export const {
  toggleCandidate,
  toggleAlley,
  togglePath,
  toggleClue,
  toggleDegree,
} = overlaySlice.actions;

export default overlaySlice.reducer;

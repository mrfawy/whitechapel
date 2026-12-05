//store status flags to enable/disable different board overlays

import { createSlice } from "@reduxjs/toolkit";

export const overlaySlice = createSlice({
  name: "overlay",
  initialState: {
    candidateEnabled: true,
    futureEnabled: false,
    alleyEnabled: false,
    pathEnabled: false,
    mincutEnabled: false,
    clueEnabled: true,
    degreeEnabled: false,
    hideoutEnabled: false,
    policeEnabled: true,
    jackEnabled: true,
  },
  reducers: {
    toggleCandidate: (state, action) => {
      state.candidateEnabled = !state.candidateEnabled;
    },
    toggleFuture: (state, action) => {
      state.futureEnabled = !state.futureEnabled;
    },
    toggleAlley: (state, action) => {
      state.alleyEnabled = !state.alleyEnabled;
    },
    togglePath: (state, action) => {
      state.pathEnabled = !state.pathEnabled;
    },
    toggleMincut: (state, action) => {
      state.mincutEnabled = !state.mincutEnabled;
    },
    toggleClue: (state, action) => {
      state.clueEnabled = !state.clueEnabled;
    },
    toggleDegree: (state, action) => {
      state.degreeEnabled = !state.degreeEnabled;
    },
    toggleHideout: (state, action) => {
      state.hideoutEnabled = !state.hideoutEnabled;
    },
  },
});

export const {
  toggleCandidate,
  toggleFuture,
  toggleAlley,
  togglePath,
  toggleMincut,
  toggleClue,
  toggleDegree,
  toggleHideout,
} = overlaySlice.actions;

export default overlaySlice.reducer;

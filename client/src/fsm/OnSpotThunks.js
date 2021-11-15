import { createAsyncThunk } from "@reduxjs/toolkit";

const defaultSpotImpl = (method) => {
  console.log("Spot State method not implemented:" + method);
};
export const onSpotClick = createAsyncThunk(
  "spot/click",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!"onSpotClick" in state) {
      defaultSpotImpl("onSpotClick");
    } else {
      state.onSpotClick(input, { dispatch, getState });
    }
  }
);

export const onSpotClick_ctrl = createAsyncThunk(
  "spot/click_ctrl",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!"onSpotClick_ctrl" in state) {
      defaultSpotImpl("onSpotClick_ctrl");
    } else {
      state.onSpotClick_ctrl(input, { dispatch, getState });
    }
  }
);
export const onSpotMouseEnter = createAsyncThunk(
  "spot/enter",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!"onSpotMouseEnter" in state) {
      defaultSpotImpl("onSpotMouseEnter");
    } else {
      state.onSpotMouseEnter(input, { dispatch, getState });
    }
  }
);

export const onSpotMouseLeave = createAsyncThunk(
  "spot/leave",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!"onSpotMouseLeave" in state) {
      defaultSpotImpl("onSpotMouseLeave");
    } else {
      state.onSpotMouseLeave(input, { dispatch, getState });
    }
  }
);

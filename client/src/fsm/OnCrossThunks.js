import { createAsyncThunk } from "@reduxjs/toolkit";

const defaultCrossImpl = (method) => {
  console.log("Cross State method not implemented:" + method);
};
export const onCrossClick = createAsyncThunk(
  "spot/click",
  async (input, { dispatch, getState }) => {
    console.log(input);
    const state = getState().FSM.currentState;
    if (!"onCrossClick" in state) {
      defaultCrossImpl("onCrossClick");
    } else {
      state.onCrossClick(input, { dispatch, getState });
    }
  }
);

export const onCrossMouseEnter = createAsyncThunk(
  "spot/enter",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!"onCrossMouseEnter" in state) {
      defaultCrossImpl("onCrossMouseEnter");
    } else {
      state.onCrossMouseEnter(input, { dispatch, getState });
    }
  }
);

export const onCrossMouseLeave = createAsyncThunk(
  "spot/leave",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!"onCrossMouseLeave" in state) {
      defaultCrossImpl("onCrossMouseLeave");
    } else {
      state.onCrossMouseLeave(input, { dispatch, getState });
    }
  }
);

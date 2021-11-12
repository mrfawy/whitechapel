import { createAsyncThunk } from "@reduxjs/toolkit";

const defaultEdgeImpl = (method) => {
  console.log("Edge state method not implemented:" + method);
};
export const onEdgeClick = createAsyncThunk(
  "next/normal",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!"onEdgeClick" in state) {
      defaultEdgeImpl("onEdgeClick");
    } else {
      state.onEdgeClick(input, { dispatch, getState });
    }
  }
);

export const onEdgeMouseEnter = createAsyncThunk(
  "next/normal",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!"onEdgeMouseEnter" in state) {
      defaultEdgeImpl("onEdgeMouseEnter");
    } else {
      state.onEdgeMouseEnter(input, { dispatch, getState });
    }
  }
);

export const onEdgeMouseLeave = createAsyncThunk(
  "next/normal",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!"onEdgeMouseLeave" in state) {
      defaultEdgeImpl("onEdgeMouseLeave");
    } else {
      state.onEdgeMouseLeave(input, { dispatch, getState });
    }
  }
);

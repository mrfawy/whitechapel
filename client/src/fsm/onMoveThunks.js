import { createAsyncThunk } from "@reduxjs/toolkit";
const defaultSpotImpl = (method) => {
  console.log("Move State method not implemented:" + method);
};
export const onMoveClick = createAsyncThunk(
  "move/click",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!"onMoveClick" in state) {
      defaultSpotImpl("onMoveClick");
    } else {
      state.onMoveClick(input, { dispatch, getState });
    }
  }
);

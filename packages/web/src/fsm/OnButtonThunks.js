import { createAsyncThunk } from "@reduxjs/toolkit";
const defaultButtonImpl = (method) => {
  console.log("Button State method not implemented:" + method);
};
export const onButtonClick = createAsyncThunk(
  "button/click",
  async ({ id, payload }, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    if (!("onButtonClick" in state)) {
      defaultButtonImpl("onButtonClick");
    } else {
      state.onButtonClick({ id, payload }, { dispatch, getState });
    }
  }
);

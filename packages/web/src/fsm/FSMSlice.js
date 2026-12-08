import { createAsyncThunk, createSlice } from "@reduxjs/toolkit";
import AlarmWhistlesState from "./AlarmWhistlesState";
import AlleyViewState from "./AlleyViewState";
import CluesAndSuspicionState from "./CluesAndSuspicionState";
import CorpseOnSideWalkState from "./CorpseOnSideWalkState";
import EscapeInTheNightState from "./EscapeInTheNightState";
import FutureState from "./FutureState";
import HuntingTheMonsterState from "./HuntingTheMonsterState";
import MincutState from "./MincutState";
import "./OnEdgeThunks";
import "./OnSpotThunks";
import ShortestPathState from "./ShortestPathState";
import StartMoveState from "./StartMoveState";

export const MINCUT_STATE = new MincutState();
export const SHORTEST_PATH_STATE = new ShortestPathState();
export const ALLEY_VIEW_STATE = new AlleyViewState();
export const FUTURE_STATE = new FutureState();

export const START_MOVE_STATE = new StartMoveState();
export const CLUES_AND_SUSPICION_STATE = new CluesAndSuspicionState();
export const CORPSE_ON_SIDEWALK_STATE = new CorpseOnSideWalkState();
export const ALARM_WHISTLES_STATE = new AlarmWhistlesState();
export const ESCAPE_IN_THE_NIGHTSTATE = new EscapeInTheNightState();
export const HUNTING_THE_MONSTER_STATE = new HuntingTheMonsterState();

export const changeCurrentState = createAsyncThunk(
  "FSM/change",
  async (payload, { dispatch, getState }) => {
    //client side knows which state to change to
    if (payload != null) {
      const state = getState().FSM;
      if ("onStateExit" in state.currentState) {
        state.currentState.onStateExit({ dispatch, getState });
      }
      if ("onStateEnter" in payload) {
        payload.onStateEnter({ dispatch, getState });
      }
      dispatch(setCurrentState(payload));
    } else {
      //Fetch corresponding state from game on server
      const serverGameState = getState().game.gameState.state;
      console.log(serverGameState);
      switch (serverGameState) {
        case 1:
          dispatch(setCurrentState(START_MOVE_STATE));
          break;
        case 2:
          dispatch(setCurrentState(CORPSE_ON_SIDEWALK_STATE));
          break;
        case 3:
          dispatch(setCurrentState(ALARM_WHISTLES_STATE));
          break;
        case "EscapeTheNight":
          dispatch(setCurrentState(ESCAPE_IN_THE_NIGHTSTATE));
          break;
        case "HuntingTheMonster":
          dispatch(setCurrentState(HUNTING_THE_MONSTER_STATE));
          break;
        case "CluesAndSuspicion":
          dispatch(setCurrentState(CLUES_AND_SUSPICION_STATE));
          break;
        default:
          break;
      }
    }
  }
);
//finite state machine (FSM)
export const FSMSlice = createSlice({
  name: "FSM",
  initialState: {
    currentState: null,
    stack: [],
  },
  reducers: {
    enterSubState: (state, { type, payload }) => {
      state.stack.push(state.currentState);
      state.currentState = payload;
      console.log("Entering substate");
      if ("onStateEnter" in state.currentState) {
        state.currentState.onStateEnter();
      }
    },
    exitSubState: (state, { type, payload }) => {
      if ("onStateExit" in state.currentState) {
        state.currentState.onStateExit();
      }
      state.currentState = state.stack.pop();
    },
    setCurrentState: (state, { type, payload }) => {
      state.currentState = payload;
    },
  },
  extraReducers: {},
});

export const { setCurrentState, enterSubState, exitSubState } =
  FSMSlice.actions;
export default FSMSlice.reducer;

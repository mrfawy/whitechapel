import {
  changeCurrentState,
  PLACE_POLICE_STATE,
  START_MOVE_STATE,
} from "./FSMSlice";
const JackTurnState = function () {
  this.name = "JackTurnState";
  this.onStateEnter = ({ dispatch, getState }) => {
    console.log("entering jackTurnState");
    console.log(getState());
  };
  this.onStateExit = ({ dispatch, getState }) => {
    console.log("exiting jackTurnState");
    console.log(getState());
  };
  this.onSpotClick = (node, { dispatch, getState }) => {};
  this.onButtonClick = ({ id, payload }, { dispatch, getState }) => {
    switch (id) {
      case "btn-night": {
        getState().game.socket.on("night/advance", () => {
          dispatch(changeCurrentState(START_MOVE_STATE));
        });
        getState().game.socket.emit("night/advance");
        break;
      }
      case "btn-coach": {
        getState().game.socket.on("next/coach", () => {
          dispatch(changeCurrentState(PLACE_POLICE_STATE));
        });
        getState().game.socket.emit("next/coach");
        break;
      }
      case "btn-alley": {
        getState().game.socket.on("next/alley", () => {
          dispatch(changeCurrentState(PLACE_POLICE_STATE));
        });
        getState().game.socket.emit("next/alley");
        break;
      }
      case "btn-normal": {
        getState().game.socket.on("next/normal", () => {
          dispatch(changeCurrentState(PLACE_POLICE_STATE));
        });
        getState().game.socket.emit("next/normal");
        break;
      }
      default:
        break;
    }
  };
};
export default JackTurnState;

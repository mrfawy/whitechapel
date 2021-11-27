import {
  changeCurrentState,
  PLACE_POLICE_STATE,
  START_MOVE_STATE,
} from "./FSMSlice";
const EscapeInTheNightState = function () {
  this.name = "Escape in the Night";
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
        getState().game.socket.emit("night/advance");
        break;
      }
      case "btn-coach": {
        getState().game.socket.emit("next/coach");
        break;
      }
      case "btn-alley": {
        getState().game.socket.emit("next/alley");
        break;
      }
      case "btn-normal": {
        getState().game.socket.emit("next/normal");
        break;
      }
      default:
        break;
    }
  };
};
export default EscapeInTheNightState;

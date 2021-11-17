import {
  moveNormal,
  moveAlley,
  moveCoach,
  advanceNight,
  setIsJackTurn,
} from "../features/gameSlice";
import {
  changeCurrentState,
  PLACE_POLICE_STATE,
  START_MOVE_STATE,
} from "./FSMSlice";
const JackTurnState = function () {
  this.name = "JackTurnState";
  this.onStateEnter = ({ dispatch, getState }) => dispatch(setIsJackTurn(true));
  this.onSpotClick = (node, { dispatch, getState }) => {};
  this.onButtonClick = ({ id, payload }, { dispatch, getState }) => {
    switch (id) {
      case "btn-night": {
        dispatch(advanceNight());
        dispatch(changeCurrentState(START_MOVE_STATE));
        break;
      }
      case "btn-coach": {
        dispatch(moveCoach());
        dispatch(changeCurrentState(PLACE_POLICE_STATE));
        break;
      }
      case "btn-alley": {
        dispatch(moveAlley());
        dispatch(changeCurrentState(PLACE_POLICE_STATE));
        break;
      }
      case "btn-normal": {
        dispatch(moveNormal());
        dispatch(changeCurrentState(PLACE_POLICE_STATE));
        break;
      }
      default:
        break;
    }
  };
};
export default JackTurnState;

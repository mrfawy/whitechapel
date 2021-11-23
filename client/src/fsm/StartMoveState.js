import { setIsJackTurn, startMove } from "../features/gameSlice";
import { PLACE_KILL_STATE, setCurrentState } from "./FSMSlice";
const StartMoveState = function () {
  this.name = "StartMoveState";
  this.getState = null;
  this.onStateEnter = ({ dispatch, getState }) => {
    this.getState = getState;
    dispatch(setIsJackTurn(true));
  };
  this.onButtonClick = ({ id, payload }, { dispatch, getState }) => {
    if (id.startsWith("btn-move")) {
      getState().game.socket.on("start/move", () => {
        dispatch(setCurrentState(PLACE_KILL_STATE));
      });
      getState().game.socket.emit("start/move", payload.id);
    }
  };
};
export default StartMoveState;

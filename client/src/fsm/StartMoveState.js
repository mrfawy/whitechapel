import { setIsJackTurn, startMove } from "../features/gameSlice";
const StartMoveState = function () {
  this.name = "StartMoveState";
  this.onStateEnter = ({ dispatch, getState }) => dispatch(setIsJackTurn(true));
  this.onButtonClick = ({ id, payload }, { dispatch, getState }) => {
    if (id.startsWith("btn-move")) {
      dispatch(startMove(payload.id));
    }
  };
};
export default StartMoveState;

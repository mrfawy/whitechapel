import { startMove } from "../features/gameSlice";
const StartMoveState = function () {
  this.name = "StartMoveState";
  this.onButtonClick = ({ id, payload }, { dispatch, getState }) => {
    if (id.startsWith("move")) {
      dispatch(startMove(payload.id));
    }
  };
};
export default StartMoveState;

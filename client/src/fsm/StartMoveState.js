import { startMove } from "../features/gameSlice";
const StartMoveState = function () {
  this.onMoveClick = (move, { dispatch, getState }) => {
    dispatch(startMove(move.id));
  };
};
export default StartMoveState;

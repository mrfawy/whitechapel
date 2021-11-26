import { addKill, setIsJackTurn } from "../features/gameSlice";
import { changeCurrentState, PLACE_POLICE_STATE } from "./FSMSlice";
const CorpseOnSideWalkState = function () {
  this.name = "A corpse on the sidewalk";
  this.onSpotClick = (node, { dispatch, getState }) => {
    getState().game.socket.emit("place/kill", node.id);
  };
};
export default CorpseOnSideWalkState;

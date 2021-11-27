import {
  setCurrentPoliceIdx,
  setHighlightedSpots,
  setHighlightedEdges,
  setIsJackTurn,
} from "../features/gameSlice";
import { serverUrl } from "../config";
import { changeCurrentState, ESCAPE_IN_THE_NIGHTSTATE } from "./FSMSlice";
const CluesAndSuspicionState = function () {
  this.name = "Clues and Suspicion";

  this.onSpotClick = (node, { dispatch, getState }) => {
    getState().game.socket.emit("search/empty", node.id);
  };

  this.onSpotClick_ctrl = (node, { dispatch, getState }) => {
    getState().game.socket.emit("search/clue", node.id);
  };
};
export default CluesAndSuspicionState;

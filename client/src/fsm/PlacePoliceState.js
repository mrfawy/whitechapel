import {
  placePolice,
  setCurrentPoliceIdx,
  setIsJackTurn,
} from "../features/gameSlice";
import { changeCurrentState, SEARCH_SPOT_STATE } from "./FSMSlice";
//todo map police for ids and then keep filling untill done
const PlacePoliceState = function () {
  this.name = "PlacePoliceState";

  this.onStateExit = ({ dispatch, getState }) => {};

  this.onCrossClick = (node, { dispatch, getState }) => {
    //add police
    getState().game.socket.emit("place/police", node.id);
  };
};
export default PlacePoliceState;

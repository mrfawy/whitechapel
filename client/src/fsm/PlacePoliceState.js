import {
  placePolice,
  setCurrentPoliceIdx,
  setIsJackTurn,
} from "../features/gameSlice";
import { changeCurrentState, SEARCH_SPOT_STATE } from "./FSMSlice";
//todo map police for ids and then keep filling untill done
const PlacePoliceState = function () {
  this.name = "PlacePoliceState";
  this.policeIds = [];
  this.placed = [];

  this.onStateEnter = ({ dispatch, getState }) => {
    this.placed = [];
    dispatch(setCurrentPoliceIdx(this.placed.length));
    dispatch(setIsJackTurn(false));
    const policePositions = getState().game.gameState.night.current.police;
    this.policeIds = policePositions.map((pos) => pos.id);
  };

  this.onStateExit = ({ dispatch, getState }) => {
    this.placed = [];
    dispatch(setCurrentPoliceIdx(this.placed.length));
  };

  //Place all police pawns
  this.onCrossClick = (node, { dispatch, getState }) => {
    if (this.placed.length < this.policeIds.length) {
      const toPlace = this.policeIds[this.placed.length];
      //add police
      if (!this.placed.includes(node.id)) {
        this.placed.push(node.id);
        dispatch(setCurrentPoliceIdx(this.placed.length));
        getState().game.socket.emit("place/police", toPlace, node.id);
      }
      if (this.placed.length === this.policeIds.length) {
        //placed all police now go next state
        dispatch(changeCurrentState(SEARCH_SPOT_STATE));
      }
    }
  };
};
export default PlacePoliceState;

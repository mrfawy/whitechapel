import { placePolice } from "../features/gameSlice";

import { changeCurrentState, SEARCH_EMPTY_SPOT_STATE } from "./FSMSlice";
//todo map police for ids and then keep filling untill done
const PlacePoliceState = function () {
  this.policeIds = [];
  this.placed = [];
  //Place all police pawns
  this.onCrossClick = (node, { dispatch, getState }) => {
    const policePositions =
      getState().game.gameState.night.current.police.positions;
    this.policeIds = policePositions.map((pos) => pos.id);
    console.log("inside state:");
    console.log(this.policeIds);
    console.log(node);
    if (this.placed.length < this.policeIds.length) {
      const toPlace = this.policeIds[this.placed.length];
      console.log("inside state:" + toPlace);
      //add police
      if (!this.placed.includes(node.id)) {
        this.placed.push(node.id);
        dispatch(placePolice({ policeId: toPlace, spotId: node.id }));
      }
    } else {
      //placed all police now go next state
      dispatch(changeCurrentState(SEARCH_EMPTY_SPOT_STATE));
    }
  };
};
export default PlacePoliceState;

import { addKill } from "../features/gameSlice";
import { changeCurrentState, PLACE_POLICE } from "./FSMSlice";
const PlaceKillState = function () {
  this.kills = [];
  //Place maximum kills as defined by current night
  this.onSpotClick = (node, { dispatch, getState }) => {
    const maxKillsToPlace = getState().game.gameState.night.current.killsLeft; // todo: read it from game state
    console.log(maxKillsToPlace);
    if (this.kills.length < maxKillsToPlace) {
      console.log(node);
      //add the kill
      if (!this.kills.includes(node.id)) {
        console.log("place kill state");
        this.kills.push(node.id);
        dispatch(addKill({ spot: node.id }));
      }
    } else {
      //placed all kills exit state
      dispatch(changeCurrentState(PLACE_POLICE));
    }
  };
};
export default PlaceKillState;

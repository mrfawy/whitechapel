import { addKill } from "../features/gameSlice";
import { changeCurrentState, PLACE_POLICE } from "./FSMSlice";
const PlaceKillState = function () {
  this.name = "PlaceKillState";
  this.kills = [];
  this.onStateEnter = () => console.log("entering place kill state");
  this.onStateExit = () => console.log("leaving place kill state");
  //Place maximum kills as defined by current night
  this.onSpotClick = (node, { dispatch, getState }) => {
    const maxKillsToPlace = getState().game.gameState.night.current.killsLeft; // todo: read it from game state
    console.log(maxKillsToPlace);
    if (this.kills.length < maxKillsToPlace) {
      //add the kill
      if (!this.kills.includes(node.id)) {
        this.kills.push(node.id);
        dispatch(addKill({ spot: node.id }));
      }
      if (this.kills.length == maxKillsToPlace) {
        dispatch(changeCurrentState(PLACE_POLICE));
      }
    }
  };
};
export default PlaceKillState;

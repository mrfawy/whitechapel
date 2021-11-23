import { addKill, setIsJackTurn } from "../features/gameSlice";
import { changeCurrentState, PLACE_POLICE_STATE } from "./FSMSlice";
const PlaceKillState = function () {
  this.name = "PlaceKillState";
  this.kills = [];
  this.onStateEnter = ({ dispatch, getState }) => {
    this.kills = [];
    dispatch(setIsJackTurn(true));
  };
  this.onStateExit = () => {
    this.kills = [];
  };
  //Place maximum kills as defined by current night
  this.onSpotClick = (node, { dispatch, getState }) => {
    const maxKillsToPlace = getState().game.gameState.night.current.killsLeft;
    console.log(maxKillsToPlace);
    if (this.kills.length < maxKillsToPlace) {
      //add the kill
      if (!this.kills.includes(node.id)) {
        this.kills.push(node.id);
        getState().game.socket.emit("kill", node.id);
      }
      if (this.kills.length === maxKillsToPlace) {
        dispatch(changeCurrentState(PLACE_POLICE_STATE));
      }
    }
  };
};
export default PlaceKillState;

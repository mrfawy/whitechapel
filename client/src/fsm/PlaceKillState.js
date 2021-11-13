import { addKill } from "../features/gameSlice";
const PlaceKillState = function () {
  this.kills = [];
  //Place maximum kills as defined by current night
  this.onSpotClick = (node, { dispatch, getState }) => {
    const maxKillsToPlace = 5; // todo: read it from game state
    if (this.kills.length < maxKillsToPlace) {
      console.log(node);
      console.log(!this.kills.includes(node.id));
      //add the kill
      if (!this.kills.includes(node.id)) {
        console.log("place kill state");
        this.kills.push(node.id);
        dispatch(addKill({ spot: node.id }));
      }
    }
  };
};
export default PlaceKillState;

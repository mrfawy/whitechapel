import { setAlley } from "../features/alleySlice";
const AlleyViewState = function () {
  this.name = "AlleyViewState";
  this.onSpotMouseEnter = (node, { dispatch, getState }) => {
    getState().game.socket.on("alley", (res) => {
      dispatch(setAlley(res));
    });
    getState().game.socket.emit("alley", node.id);
  };
};
export default AlleyViewState;

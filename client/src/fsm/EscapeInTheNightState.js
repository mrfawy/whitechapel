const EscapeInTheNightState = function () {
  this.name = "Escape in the Night";

  this.onSpotClick = (node, { dispatch, getState }) => {
    console.log("moving jack");
    getState().game.socket.emit("move/jack", node.id);
  };
  this.onButtonClick = ({ id, payload }, { dispatch, getState }) => {
    switch (id) {
      case "btn-coach": {
        getState().game.socket.emit("next/coach");
        break;
      }
      case "btn-alley": {
        getState().game.socket.emit("next/alley");
        break;
      }
      case "btn-normal": {
        getState().game.socket.emit("next/normal");
        break;
      }
      default:
        break;
    }
  };
};
export default EscapeInTheNightState;

const AlarmWhistlesState = function () {
  this.name = "Alarm Whistles";

  this.onCrossClick = (node, { dispatch, getState }) => {
    //add police
    getState().game.socket.emit("place/police", node.id);
  };
};
export default AlarmWhistlesState;

import React, { useReducer, useRef, useState, useEffect } from "react";
import {
  INITIAL_VALUE,
  ReactSVGPanZoom,
  TOOL_NONE,
  fitSelection,
  zoomOnViewerCenter,
  fitToViewer,
} from "react-svg-pan-zoom";
import Game from "./Game";
import Graph from "./Graph";
const clickBobbie = (ev) => console.log(ev);

function Board({ width, height, actionState, setActionState }) {
  const Viewer = useRef(null);
  const [tool, setTool] = useState(TOOL_NONE);
  const [value, setValue] = useState(INITIAL_VALUE);

  useEffect(() => {
    Viewer.current.fitToViewer();
  }, []);

  /* Read all the available methods in the documentation */
  const _zoomOnViewerCenter1 = () => Viewer.current.zoomOnViewerCenter(1.1);
  const _fitSelection1 = () => Viewer.current.fitSelection(40, 40, 200, 200);
  const _fitToViewer1 = () => Viewer.current.fitToViewer();

  /* keep attention! handling the state in the following way doesn't fire onZoom and onPam hooks */
  const _zoomOnViewerCenter2 = () => setValue(zoomOnViewerCenter(value, 1.1));
  const _fitSelection2 = () => setValue(fitSelection(value, 40, 40, 200, 200));
  const _fitToViewer2 = () => setValue(fitToViewer(value));
  return (
    <ReactSVGPanZoom
      ref={Viewer}
      width={width}
      height={width}
      tool={tool}
      onChangeTool={setTool}
      value={value}
      onChangeValue={setValue}
    >
      <svg width={width * 2} height={height * 4}>
        <Game />
      </svg>
    </ReactSVGPanZoom>
  );
}

export default Board;

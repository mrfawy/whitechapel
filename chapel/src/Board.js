import React, { useReducer, useRef, useState, useEffect } from "react";
import {
  INITIAL_VALUE,
  ReactSVGPanZoom,
  TOOL_NONE,
  fitSelection,
  zoomOnViewerCenter,
  fitToViewer,
} from "react-svg-pan-zoom";

import { TransformWrapper, TransformComponent } from "react-zoom-pan-pinch";
import Game from "./Game";
import Graph from "./Graph";
const clickBobbie = (ev) => console.log(ev);

function Board({ width, height, actionState, setActionState }) {
  return (
    <div width={width} height={height}>
      <TransformWrapper
        initialScale={0.5}
        minScale={0.25}
        maxScale={4}
        centerZoomedOut={true}
        doubleClick={{ mode: "reset" }}
      >
        <TransformComponent
          wrapperStyle={{ width: width, height: height }}
          wdth={width}
          height={height}
        >
          <svg width={width * 4} height={height * 4}>
            <Game />
          </svg>
        </TransformComponent>
      </TransformWrapper>
    </div>
  );
}

export default Board;

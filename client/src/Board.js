import React from "react";
import { TransformWrapper, TransformComponent } from "react-zoom-pan-pinch";
import Game from "./Game";
import bkground from "./images/large_orig.jpg";
import MoveLegend from "./MoveLegend";

function Board({ width, height, actionState, setActionState }) {
  return (
    <div>
      <TransformWrapper
        initialScale={0.5}
        minScale={0.25}
        maxScale={4}
        centerZoomedOut={true}
        doubleClick={{ mode: "reset" }}
      >
        <TransformComponent wrapperStyle={{ width: width, height: height }}>
          <svg width={width * 4} height={height * 4}>
            <image href={bkground} preserveAspectRatio="none" opacity={0.8} />
            <Game />
            <MoveLegend />
          </svg>
        </TransformComponent>
      </TransformWrapper>
    </div>
  );
}

export default Board;

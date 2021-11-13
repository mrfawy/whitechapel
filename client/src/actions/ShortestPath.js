import React from "react";
import { useSelector, useDispatch } from "react-redux";
import Button from "react-bootstrap/Button";
import {
  getJackShortestPaths,
  getJackSimplePaths,
  prevPath,
  nextPath,
} from "../features/pathSlice";

function ShortestPath() {
  const paths = useSelector((state) => state.path.paths);
  const currentPathIdx = useSelector((state) => state.path.currentPathIdx);
  const dispatch = useDispatch();
  const fetchShortestPaths = () =>
    dispatch(getJackShortestPaths({ source: "n89", target: "n36" }));
  const fetchSimplePaths = () =>
    dispatch(getJackSimplePaths({ source: "n0", target: "n83", cutoff: 8 }));

  const onNext = () => {
    dispatch(nextPath());
  };
  const onPrev = () => {
    dispatch(prevPath());
  };

  return (
    <>
      <Button variant="secondary" onClick={fetchShortestPaths}>
        Shortest Paths
      </Button>
      <Button variant="secondary" onClick={fetchSimplePaths}>
        Simple Paths
      </Button>
      <div>
        <div>
          {" "}
          #Paths({currentPathIdx + 1}/{paths ? paths.length : 0}):
          {paths && paths[currentPathIdx].length}
          <Button variant="secondary" onClick={onPrev}>
            P
          </Button>
          <Button variant="secondary" onClick={onNext}>
            N
          </Button>
        </div>
      </div>
    </>
  );
}

export default ShortestPath;

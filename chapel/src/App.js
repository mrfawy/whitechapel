import React,{useState,useEffect} from 'react'
import Board from './Board'

function App() {
const [screenSize, getDimension] = useState({
    dynamicWidth: window.innerWidth,
    dynamicHeight: window.innerHeight
  });
  const setDimension = () => {
    getDimension({
      dynamicWidth: window.innerWidth,
      dynamicHeight: window.innerHeight
    })
  }
  useEffect(() => {
    window.addEventListener('resize', setDimension);
    
    return(() => {
        window.removeEventListener('resize', setDimension);
    })
  }, [screenSize])
    return (
        <Board width={screenSize.dynamicWidth} height={screenSize.dynamicHeight}/>
    )
}

export default App

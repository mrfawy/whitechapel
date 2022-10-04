const prod = {
  API_URL: "https://whitechapel-api.herokuapp.com",
};
const dev = {
  //same when running in docker
  API_URL: "http://localhost:5000",
  //enable when testing within LAN to be server IP address
  // API_URL: "http://192.168.10.2:8000",
};
export const config = process.env.NODE_ENV === "development" ? dev : prod;

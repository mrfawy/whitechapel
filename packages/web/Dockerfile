FROM node:16
WORKDIR /

# add `/node_modules/.bin` to $PATH
ENV PATH /node_modules/.bin:$PATH

# COPY package.json ./
# COPY package-lock.json ./

# add app
COPY . ./
# install app dependencies
RUN npm install --silent

EXPOSE 3000
# start app
CMD ["npm","run", "start"]

var districts = [
  {id: 'Ludhiana',     lat: 30.90, lon: 75.85},
  {id: 'Amritsar',     lat: 31.63, lon: 74.87},
  {id: 'Patiala',      lat: 30.34, lon: 76.38},
  {id: 'Sangrur',      lat: 30.25, lon: 75.84},
  {id: 'Bathinda',     lat: 30.21, lon: 74.95},
  {id: 'Karnal',       lat: 29.69, lon: 76.99},
  {id: 'Hisar',        lat: 29.15, lon: 75.72},
  {id: 'Sirsa',        lat: 29.53, lon: 75.03},
  {id: 'Kurukshetra',  lat: 29.97, lon: 76.88},
  {id: 'Rohtak',       lat: 28.90, lon: 76.57},
  {id: 'Meerut',       lat: 28.98, lon: 77.71},
  {id: 'Bulandshahr',  lat: 28.41, lon: 77.85},
  {id: 'Aligarh',      lat: 27.89, lon: 78.08},
  {id: 'Agra',         lat: 27.18, lon: 78.01},
  {id: 'Bareilly',     lat: 28.37, lon: 79.43}
];

var seasons = [
  {name: '2018-19', start: '2018-11-15', end: '2019-04-15'},
  {name: '2019-20', start: '2019-11-15', end: '2020-04-15'},
  {name: '2020-21', start: '2020-11-15', end: '2021-04-15'}
];

function maskS2(img) {
  var scl = img.select('SCL');
  var mask = scl.eq(4).or(scl.eq(5));
  return img.updateMask(mask).select(['B4', 'B8']).divide(10000)
            .copyProperties(img, ['system:time_start']);
}

var allFeatures = [];

seasons.forEach(function(s) {
  var col = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate(s.start, s.end)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
    .map(maskS2);

  districts.forEach(function(d) {
    var roi = ee.Geometry.Point([d.lon, d.lat]).buffer(5000);
    var fc = col.filterBounds(roi).map(function(img) {
      var stats = img.reduceRegion({
        reducer: ee.Reducer.mean(),
        geometry: roi,
        scale: 100,
        maxPixels: 1e8
      });
      return ee.Feature(null, {
        field_id: d.id,
        season: s.name,
        observation_date: ee.Date(img.get('system:time_start')).format('YYYY-MM-dd'),
        red_reflectance: stats.get('B4'),
        nir_reflectance: stats.get('B8')
      });
    }).filter(ee.Filter.notNull(['red_reflectance', 'nir_reflectance']));
    allFeatures.push(fc);
  });
});

var merged = ee.FeatureCollection(allFeatures).flatten();

Export.table.toDrive({
  collection: merged,
  description: 'PT355_Sentinel2_Wheat',
  fileNamePrefix: 'satellite_observations',
  fileFormat: 'CSV',
  selectors: ['field_id', 'season', 'observation_date', 'red_reflectance', 'nir_reflectance']
});
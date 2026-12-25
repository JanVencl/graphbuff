# Time series

A time series is a value with many points: times in order, and one or more named columns of
numbers. It is kept in a single property, such as all closing prices of a stock on its node.
Functions called `ts.*` make, read and compute with it in Cypher.

This guide goes from the first series to a graph full of them. The examples build on each other and
can be run in this order in an empty database. Results are shown as JSON, one line per row. Every
function and option is in the [reference](Cypher.md#creating-time-series).

- [When to use one](#when-to-use-one)
- [First steps](#first-steps)
- [Getting data in](#getting-data-in)
- [Reading](#reading)
- [Adding and correcting points](#adding-and-correcting-points)
- [Computing](#computing)
- [Time zones](#time-zones)
- [Series in a graph](#series-in-a-graph)
- [Moving from JSON strings](#moving-from-json-strings)
- [Over HTTP and Bolt](#over-http-and-bolt)
- [For AI agents](#for-ai-agents)
- [Limits](#limits)
- [Size and speed](#size-and-speed)

## When to use one

| Use | For |
|-----|-----|
| **a series** | many numbers over time that belong to one node or relationship and are read as ranges or as a whole: prices, sensor readings, daily totals |
| **a node per point** | points with relationships of their own (a trade with its buyer and seller), with texts or other values than numbers, or that are looked up by their values through an index |
| **a relationship property** | a single number and date per pair, such as the price of one purchase |

Both can be used together: keep trades as nodes, and make a series of them with
[`ts.collect`](#from-rows-and-nodes) for the computing.

A series is one value for `SET` and `RETURN`. To add points to a stored one, use
[`ts.append`](#adding-and-correcting-points), which does not write the whole series.

## First steps

`ts.create` takes a list of times and a map with a list of numbers per column. `SET` stores the series
like any other value:

```cypher
CREATE (s:Stock {symbol: 'DEMO'})
SET s.prices = ts.create(
  [date('2024-01-02'), date('2024-01-03'), date('2024-01-04')],
  {close: [100, 104, 103], volume: [300, 250, null]})
RETURN s.prices
```
```json
{"$type": "series",
 "times": ["2024-01-02T00:00Z", "2024-01-03T00:00Z", "2024-01-04T00:00Z"],
 "columns": {"close": [100.0, 104.0, 103.0], "volume": [300.0, 250.0, null]}}
```

The `null` is a gap: the point is there, but has no volume. Read a point, or a column:

```cypher
MATCH (s:Stock {symbol: 'DEMO'})
RETURN ts.last(s.prices), ts.values(s.prices, 'close'), size(s.prices)
```
```json
[{"close": 103.0, "time": "2024-01-04T00:00Z", "volume": null}, [100.0, 104.0, 103.0], 3]
```

A series has no properties, so it is `ts.last(s.prices).close` and not `s.prices.close`.

```cypher
MATCH (s:Stock {symbol: 'DEMO'}) DELETE s RETURN count(*) AS deleted
```
```json
1
```

## Getting data in

### From CSV

`LOAD CSV` gives strings, so convert them. With this file `prices.csv` in the import directory
(`storage.import_dir`, see [Configuration](Configuration.md)):

```csv
symbol,day,close,volume
ACME,2024-01-02,100,300
ACME,2024-01-03,104,250
ACME,2024-01-04,103,
ACME,2024-01-08,110,400
INIT,2024-01-02,40,50
INIT,2024-01-03,42,70
INIT,2024-01-04,41,60
INIT,2024-01-08,38,90
NOVA,2024-01-02,20,900
NOVA,2024-01-03,21,800
NOVA,2024-01-04,21,700
NOVA,2024-01-08,22,850
```

```cypher
LOAD CSV WITH HEADERS FROM 'file:///prices.csv' AS row
WITH row.symbol AS symbol,
     ts.collect(date(row.day), {close: toFloat(row.close), volume: toFloat(row.volume)}) AS prices
CREATE (s:Stock {symbol: symbol, prices: prices})
RETURN symbol, size(prices) ORDER BY symbol
```
```json
["ACME", 4]
["INIT", 4]
["NOVA", 4]
```

[`ts.collect`](Cypher.md#time-series-from-rows) is an aggregate, like `collect()`: here it makes one
series per symbol. The rows may come in any order.

### From rows and nodes

`ts.collect` works on any rows, such as those of nodes with a point each:

```cypher
UNWIND [{at: datetime('2024-01-02T09:00:10Z'), price: 100, size: 5},
        {at: datetime('2024-01-02T09:00:50Z'), price: 101, size: 1},
        {at: datetime('2024-01-02T09:01:20Z'), price: 99, size: 2}] AS trade
CREATE (t:Trade) SET t = trade
WITH t
MATCH (s:Stock {symbol: 'ACME'})
CREATE (t)-[:OF]->(s)
RETURN count(*) AS trades
```
```json
3
```

```cypher
MATCH (t:Trade)-[:OF]->(s:Stock {symbol: 'ACME'})
RETURN ts.collect(t.at, {price: t.price, volume: t.size}) AS trades
```
```json
{"$type": "series",
 "times": ["2024-01-02T09:00:10Z", "2024-01-02T09:00:50Z", "2024-01-02T09:01:20Z"],
 "columns": {"price": [100.0, 101.0, 99.0], "volume": [5.0, 1.0, 2.0]}}
```

A client that has the points already sends them as a list of maps, for `ts.fromRows($rows)`. See
[Over HTTP and Bolt](#over-http-and-bolt).

### From JSON

[`ts.fromJson`](Cypher.md#time-series-from-and-to-json) reads JSON text. Name the key of the time and,
if times are numbers, their unit:

```cypher
RETURN ts.fromJson('[{"t": 1704186000000, "c": 101.5}, {"t": 1704186060000, "c": 102}]', {time: 't', unit: 'ms'})
```
```json
{"$type": "series", "times": ["2024-01-02T09:00Z", "2024-01-02T09:01Z"], "columns": {"c": [101.5, 102.0]}}
```

If nodes hold such texts already, see [Moving from JSON strings](#moving-from-json-strings).

## Reading

```cypher
MATCH (s:Stock {symbol: 'ACME'})
RETURN {
  first: ts.first(s.prices).close,
  on_a_day: ts.at(s.prices, date('2024-01-03')).close,
  on_a_sunday: ts.at(s.prices, date('2024-01-07')),
  january_3_to_7: ts.values(ts.slice(s.prices, date('2024-01-03'), date('2024-01-08')), 'close'),
  last_two: ts.values(ts.tail(s.prices, 2), 'close'),
  busy_days: ts.times(ts.filter(s.prices, 'volume', '>=', 300))
}
```
```json
{"busy_days": ["2024-01-02T00:00Z", "2024-01-08T00:00Z"],
 "first": 100.0,
 "january_3_to_7": [104.0, 103.0],
 "last_two": [103.0, 110.0],
 "on_a_day": 104.0,
 "on_a_sunday": {"close": 103.0, "time": "2024-01-04T00:00Z", "volume": null}}
```

* **`ts.at`** gives the point at a time. If there is none, it gives the one before, whose `time` tells how
  old it is. Other modes give the next one, the nearest, or a value on the line between two
* **`ts.slice`** includes the first time and leaves out the second. Of a stored property, as here, it reads
  only the points it needs, as does `ts.range(s, 'prices', $from, $to)` with the property's name as a string

`ts.toRows` turns points into rows, to go on in plain Cypher:

```cypher
MATCH (s:Stock)
UNWIND ts.toRows(s.prices) AS point
WITH s, point WHERE point.close > 100
RETURN s.symbol, toString(date(point.time)), point.close
```
```json
["ACME", "2024-01-03", 104.0]
["ACME", "2024-01-04", 103.0]
["ACME", "2024-01-08", 110.0]
```

`ts.info` describes a series: its number of points, first and last time, columns, zone and gaps. More
under [Reading time series](Cypher.md#reading-time-series) and
[Cutting and reshaping](Cypher.md#cutting-and-reshaping-time-series).

## Adding and correcting points

`ts.append` adds a point to the series in a property:

```cypher
MATCH (s:Stock {symbol: 'ACME'})
CALL ts.append(s, 'prices', {time: date('2024-01-09'), close: 108, volume: 350}) YIELD added, replaced
RETURN added, replaced, size(s.prices), ts.last(s.prices).close
```
```json
[1, 0, 5, 108.0]
```

* **The same time again** replaces the value. So this also corrects points, and running it twice does no
  harm
* **Gaps** in the new points leave the values that are there
* **A first point** works too: the series is made if there is none
* **Several points at once** are a list of rows, lists by column (`{time: [...], close: [...]}`) or a
  series. They cost little more than one point

`ts.deleteRange` removes the points from a time on and before another. Here a point lands on a Sunday by
mistake, and is taken out again:

```cypher
MATCH (s:Stock {symbol: 'ACME'})
CALL ts.append(s, 'prices', {time: date('2024-01-07'), close: 1}) YIELD added
CALL ts.deleteRange(s, 'prices', date('2024-01-07'), date('2024-01-08')) YIELD removed
RETURN added, removed, size(s.prices)
```
```json
[1, 1, 5]
```

Null leaves a side open: `ts.deleteRange(s, 'prices', null, $from)` drops old points.

More under [Changing stored time series](Cypher.md#changing-stored-time-series). For changes that these
do not make, `SET` the property to a new series, such as `ts.filter(s.prices, 'volume', '>', 0)`. That
writes all of it.

## Computing

The functions take a series and give a new one. The one that is stored stays as it is, unless you `SET` it.

### Changes

```cypher
MATCH (s:Stock {symbol: 'ACME'})
WITH ts.select(s.prices, 'close') AS close
RETURN {
  change: ts.values(ts.diff(close)),
  percent: [x IN ts.values(ts.pctChange(close)) | round(x * 100, 2)],
  highest_so_far: ts.values(ts.cumMax(close))
}
```
```json
{"change": [null, 4.0, -1.0, 7.0, -2.0],
 "highest_so_far": [100.0, 104.0, 104.0, 110.0, 110.0],
 "percent": [null, 4.0, -0.96, 6.8, -1.82]}
```

`ts.pctChange` gives fractions: `0.04` is 4 %. More under
[Changes and running totals](Cypher.md#changes-and-running-totals).

### Gaps

The volume of 4 January is missing, and so are the points of the days after it. The first is a gap to
fill or drop, the second for `ts.gaps` to find:

```cypher
MATCH (s:Stock {symbol: 'ACME'})
RETURN {
  volume: ts.values(s.prices, 'volume'),
  filled: ts.values(ts.fill(s.prices, 'previous'), 'volume'),
  complete: size(ts.dropGaps(s.prices)),
  missing: ts.gaps(s.prices, '1d')
}
```
```json
{"complete": 4,
 "filled": [300.0, 250.0, 250.0, 400.0, 350.0],
 "missing": [{"from": "2024-01-04T00:00Z", "missing": 3, "to": "2024-01-08T00:00Z"}],
 "volume": [300.0, 250.0, null, 400.0, 350.0]}
```

`ts.gaps` knows no weekends: 6 and 7 January 2024 were one. More under
[Gaps and missing points](Cypher.md#gaps-and-missing-points).

### Periods

[Periods](Cypher.md#periods) are strings such as `'5m'` (minutes), `'1h'`, `'1d'`, `'1w'` and `'1mo'`
(months). `ts.resample` makes one point of each period that has points:

```cypher
MATCH (s:Stock {symbol: 'ACME'})
RETURN ts.toRows(ts.resample(s.prices, '1w', {agg: {close: ['last', 'max'], volume: 'sum'}}))
```
```json
[{"close_last": 103.0, "close_max": 104.0, "time": "2024-01-01T00:00Z", "volume": 550.0},
 {"close_last": 108.0, "close_max": 110.0, "time": "2024-01-08T00:00Z", "volume": 750.0}]
```

Without `agg`, columns called open, high, low, close and volume get the right aggregate by their name, and
others their last value. More under [Resampling](Cypher.md#resampling-time-series).

To group rows instead of points, `ts.bucket` gives the start of the period that a time is in:

```cypher
MATCH (t:Trade)
WITH ts.bucket(t.at, '1m') AS minute, avg(t.price) AS price
RETURN minute, price ORDER BY minute
```
```json
["2024-01-02T09:00Z", 100.5]
["2024-01-02T09:01Z", 99.0]
```

### Bars

`ts.ohlc` makes bars of single prices, with open, high, low, close and volume:

```cypher
MATCH (t:Trade)-[:OF]->(s:Stock {symbol: 'ACME'})
WITH ts.collect(t.at, {price: t.price, volume: t.size}) AS trades
RETURN ts.toRows(ts.ohlc(trades, '1m'))
```
```json
[{"close": 101.0, "high": 101.0, "low": 100.0, "open": 100.0, "time": "2024-01-02T09:00Z", "volume": 6.0},
 {"close": 99.0, "high": 99.0, "low": 99.0, "open": 99.0, "time": "2024-01-02T09:01Z", "volume": 2.0}]
```

### A full calendar

`ts.asFreq` adds the days without a point, here each with the price of the day before:

```cypher
MATCH (s:Stock {symbol: 'ACME'})
WITH ts.select(s.prices, 'close') AS close
RETURN ts.inferPeriod(close) AS period, ts.toRows(ts.tail(ts.asFreq(close, '1d', {fill: 'previous'}), 5)) AS days
```
```json
["1d", [{"close": 103.0, "time": "2024-01-05T00:00Z"},
        {"close": 103.0, "time": "2024-01-06T00:00Z"},
        {"close": 103.0, "time": "2024-01-07T00:00Z"},
        {"close": 110.0, "time": "2024-01-08T00:00Z"},
        {"close": 108.0, "time": "2024-01-09T00:00Z"}]]
```

Without `fill`, the new days are gaps. A point that is not at the start of a day would be an error, so that
none gets lost; `ts.resample` makes one per day first. More under
[Regular steps](Cypher.md#regular-steps).

### Rolling windows

`ts.rolling` gives an aggregate over the last points, or over the last time such as `'20d'`, at each
point. `ts.join` puts it next to the prices:

```cypher
MATCH (s:Stock {symbol: 'ACME'})
WITH ts.select(s.prices, 'close') AS close
WITH ts.join([close, ts.rolling(close, 3, 'avg')], {prefixes: ['', 'avg_']}) AS both
RETURN ts.toRows(ts.tail(both, 2))
```
```json
[{"avg_close": 105.66666666666667, "close": 110.0, "time": "2024-01-08T00:00Z"},
 {"avg_close": 107.0, "close": 108.0, "time": "2024-01-09T00:00Z"}]
```

The first points, with fewer than 3 before them, have a gap. More under
[Rolling windows](Cypher.md#rolling-windows).

### Compared with earlier

`ts.periodToDate` gives the bar so far in each week, month or year, and `ts.samePeriod` the values one period
earlier:

```cypher
MATCH (s:Stock {symbol: 'ACME'})
WITH ts.select(s.prices, 'close') AS close
WITH ts.join([close, ts.periodToDate(close, '1w', {agg: 'max'}), ts.samePeriod(close, '1w')],
  {prefixes: ['', 'week_high_', 'week_before_']}) AS all
RETURN ts.toRows(ts.tail(all, 2))
```
```json
[{"close": 110.0, "time": "2024-01-08T00:00Z", "week_before_close": null, "week_high_close": 110.0},
 {"close": 108.0, "time": "2024-01-09T00:00Z", "week_before_close": 100.0, "week_high_close": 110.0}]
```

8 January is a Monday, so its week is new. The Monday before has no price: without a point at exactly the same
time there is a gap, unless the option `tolerance` allows an older one. `close / ts.samePeriod(close, '1y') - 1`
is the change over a year. More under
[Comparing periods](Cypher.md#comparing-periods).

### Kept resampled series

`ts.createRollup` keeps a resampled series beside the first one and updates it with every change. Here, all
`:Stock` nodes get weekly prices in the property `weekly`, made from `prices`:

```cypher
CALL ts.createRollup('Stock', 'prices', 'weekly', '1w')
```
```json
true
```

```cypher
MATCH (s:Stock {symbol: 'ACME'})
CALL ts.append(s, 'prices', {time: date('2024-01-10'), close: 111, volume: 80}) YIELD added
RETURN added
```
```json
1
```

```cypher
MATCH (s:Stock {symbol: 'ACME'}) RETURN ts.toRows(ts.select(s.weekly, 'close'))
```
```json
[{"close": 103.0, "time": "2024-01-01T00:00Z"}, {"close": 111.0, "time": "2024-01-08T00:00Z"}]
```

A new point changes only its own week, however long the series is. So a chart over years reads a short series.
`ts.rollups` lists the rollups, and `ts.dropRollup` removes one with the series that it keeps:

```cypher
CALL ts.dropRollup('Stock', 'weekly')
```
```json
true
```

```cypher
MATCH (s:Stock {symbol: 'ACME'})
CALL ts.deleteRange(s, 'prices', date('2024-01-10'), null) YIELD removed
RETURN removed, s.weekly IS NULL
```
```json
[1, true]
```

More under [Rollups](Cypher.md#rollups).

### Several series

`ts.join` matches points by their time, and `ts.merge` puts points of all series into one. For two
stocks side by side:

```cypher
MATCH (a:Stock {symbol: 'ACME'}), (b:Stock {symbol: 'INIT'})
WITH ts.join([ts.select(a.prices, 'close'), ts.select(b.prices, 'close')],
  {how: 'inner', prefixes: ['acme_', 'init_']}) AS both
RETURN ts.last(both)
```
```json
{"acme_close": 110.0, "init_close": 38.0, "time": "2024-01-08T00:00Z"}
```

9 January is not in the result, as only ACME has it. With `how: 'left'` and `fill: 'previous'`, INIT would
have its price of the day before there. More under [Combining](Cypher.md#combining-time-series).

Trades and quotes hardly ever have the same time. `ts.asof` puts the last quote before each trade beside it:

```cypher
MATCH (t:Trade)-[:OF]->(s:Stock {symbol: 'ACME'})
WITH ts.collect(t.at, {price: t.price}) AS trades
WITH trades, ts.fromRows([
  {time: datetime('2024-01-02T09:00:08Z'), bid: 99.5, ask: 100},
  {time: datetime('2024-01-02T09:00:49Z'), bid: 100.5, ask: 101},
  {time: datetime('2024-01-02T09:00:55Z'), bid: 98, ask: 99}]) AS quotes
RETURN ts.toRows(ts.asof(trades, quotes, {tolerance: '10s', age: 'seconds'}))
```
```json
[{"ask": 100.0, "bid": 99.5, "price": 100.0, "seconds": 2.0, "time": "2024-01-02T09:00:10Z"},
 {"ask": 101.0, "bid": 100.5, "price": 101.0, "seconds": 1.0, "time": "2024-01-02T09:00:50Z"},
 {"ask": null, "bid": null, "price": 99.0, "seconds": null, "time": "2024-01-02T09:01:20Z"}]
```

Before the last trade, the newest quote was 25 seconds old, more than the `tolerance`. A quote that came after a trade is never used,
unless the option `direction` asks for it. More under
[Matching the nearest points](Cypher.md#matching-the-nearest-points).

## Time zones

Times are instants. A series without a time zone shows them in UTC, and its days are those of UTC. The
option `timezone` gives it a zone, whose days, weeks and months then count, summer time included:

```cypher
WITH [datetime('2024-01-02T22:30Z'), datetime('2024-01-02T23:30Z')] AS times
RETURN ts.toRows(ts.resample(ts.create(times, [1, 2]), '1d', {agg: 'count'})) AS utc,
       ts.toRows(ts.resample(ts.create(times, [1, 2], {timezone: 'Europe/Prague'}), '1d', {agg: 'count'})) AS prague
```
```json
[[{"time": "2024-01-02T00:00Z", "value": 2.0}],
 [{"time": "2024-01-02T00:00+01:00[Europe/Prague]", "value": 1.0}, {"time": "2024-01-03T00:00+01:00[Europe/Prague]", "value": 1.0}]]
```

* **Dates and local times** are read in that zone: `date('2024-01-02')` is midnight there
* **Daily data** without a time of day needs no zone. Midnight in UTC is fine for all of it
* **For one call,** `ts.resample` and `ts.bucket` take the option `timezone` too
* **To give a stored series a zone,** use `ts.merge([s], {timezone: 'Europe/Prague'})`. The instants stay

## Series in a graph

The series are on nodes, so relationships choose which ones to compute with. Two sectors, and two
people who hold shares:

```cypher
MATCH (acme:Stock {symbol: 'ACME'}), (init:Stock {symbol: 'INIT'}), (nova:Stock {symbol: 'NOVA'})
CREATE (tech:Sector {name: 'Technology'}), (energy:Sector {name: 'Energy'}),
       (acme)-[:IN]->(tech), (init)-[:IN]->(tech), (nova)-[:IN]->(energy),
       (ann:Portfolio {owner: 'Ann'})-[:HOLDS {shares: 10}]->(acme),
       (ann)-[:HOLDS {shares: 5}]->(init),
       (ann)-[:HOLDS {shares: 100}]->(nova),
       (:Portfolio {owner: 'Bob'})-[:HOLDS {shares: 20}]->(init)
RETURN count(*) AS done
```
```json
1
```

**Which sectors made or lost money in each portfolio, from 2 to 8 January?**

```cypher
MATCH (p:Portfolio)-[h:HOLDS]->(s:Stock)-[:IN]->(sector:Sector)
WITH p, sector, h.shares * (ts.at(s.prices, date('2024-01-08')).close - ts.at(s.prices, date('2024-01-02')).close) AS gain
RETURN p.owner, sector.name, sum(gain) AS gain ORDER BY p.owner, gain DESC
```
```json
["Ann", "Energy", 200.0]
["Ann", "Technology", 90.0]
["Bob", "Technology", -40.0]
```

**What was each portfolio worth, day by day?** A series times a number is a series, and the aggregate
`ts.sumAll` adds up those of all rows:

```cypher
MATCH (:Portfolio {owner: 'Ann'})-[h:HOLDS]->(s:Stock)
RETURN ts.sumAll(ts.select(s.prices, 'close') * h.shares) AS value
```
```json
{"$type": "series",
 "times": ["2024-01-02T00:00Z", "2024-01-03T00:00Z", "2024-01-04T00:00Z", "2024-01-08T00:00Z", "2024-01-09T00:00Z"],
 "columns": {"close": [3200.0, 3350.0, 3335.0, 3490.0, null]}}
```

The gap at the end is no mistake: only ACME has a price on 9 January, so there is no total. `ts.sumAll` does
not leave out a stock unseen. The option `missing` chooses otherwise: `'previous'` counts the last price
there is, `'drop'` leaves out the day, and `'skip'` adds up what is there
([more](Cypher.md#combining-the-time-series-of-many-rows)).

As with other aggregates, the rest of the row makes the groups:

```cypher
MATCH (p:Portfolio)-[h:HOLDS]->(s:Stock)
WITH p, ts.sumAll(ts.slice(ts.select(s.prices, 'close'), null, date('2024-01-09')) * h.shares) AS worth
RETURN p.owner, ts.values(worth), round(ts.last(ts.pctChange(worth, size(worth) - 1)).close * 100, 1) AS percent
ORDER BY p.owner
```
```json
["Ann", [3200.0, 3350.0, 3335.0, 3490.0], 9.1]
["Bob", [800.0, 840.0, 820.0, 760.0], -5.0]
```

**How did each sector move on average?** `ts.avgAll` makes one series of the changes of all its stocks:

```cypher
MATCH (sector:Sector)<-[:IN]-(s:Stock)
WITH sector, ts.avgAll(ts.pctChange(ts.select(s.prices, 'close')), {missing: 'skip'}) AS moves
RETURN sector.name, [x IN ts.values(moves) | round(x * 100, 2)] AS percent ORDER BY sector.name
```
```json
["Energy", [null, 5.0, 0.0, 4.76]]
["Technology", [null, 4.5, -1.67, -0.26, -1.82]]
```

The last value of Technology is that of ACME alone, as INIT has no price on 9 January.

`algo.correlate` compares the changes of every pair of series. Its `.write` form makes the pairs relationships,
which graph algorithms such as `algo.louvain` can use:

```cypher
CALL algo.correlate.write('Stock', 'prices', {minPoints: 3, minCorrelation: 0.5,
  writeRelationshipType: 'MOVES_WITH', writeProperty: 'correlation'})
YIELD nodesCompared, relationshipsWritten
MATCH (a:Stock)-[r:MOVES_WITH]->(b:Stock)
RETURN nodesCompared, a.symbol, b.symbol, round(r.correlation, 2) AS correlation
```
```json
[3, "ACME", "NOVA", 0.92]
```

Real data has more days, and should not need `minPoints`. With `period: '1d'`, series are compared by the day even
if their points are at different times. More under [Kernels](Kernels.md#graph-algorithms).

## Moving from JSON strings

Many graphs keep prices as JSON text in a property. Four steps make series of them, and the text stays
until the end. Say there are coins like these:

```cypher
CREATE (:Coin {symbol: 'BTC', pricesJson: '[{"t": 1704153600000, "c": 44180.5}, {"t": 1704157200000, "c": 44210}]'}),
       (:Coin {symbol: 'ETH', pricesJson: '[{"t": 1704153600000, "c": "2352.1"}, {"t": 1704157200000, "c": null}]'}),
       (:Coin {symbol: 'NEW'})
RETURN count(*) AS done
```
```json
1
```

### 1. Find the options

Look at a text, and find its shape in this table:

| Text | Options |
|------|---------|
| `[{"t": 1704153600000, "c": 101.5}]` | `{time: 't', unit: 'ms'}` |
| `[{"time": "2024-01-02T00:00:00Z", "c": 101.5}]` | none |
| `[{"date": "2024-01-02", "c": 101.5, "note": "x"}]` | `{time: 'date', columns: ['c']}`, which leaves out the text |
| `[[1704153600, 101.5]]` | `{unit: 's'}`. The column is called `value` |
| `[[1704153600, 101.5, 300]]` | `{unit: 's', columns: ['close', 'volume']}` |
| `{"t": [1704153600], "c": [101.5]}` | `{time: 't', unit: 's'}` |

Seconds have 10 digits and milliseconds 13. Times as text without an offset are UTC, unless `timezone`
says otherwise. Add `duplicates: 'error'`, so that no point gets lost without a word if a time comes
twice. Then try it on one node, without storing anything:

```cypher
MATCH (c:Coin {symbol: 'BTC'})
RETURN ts.toRows(ts.fromJson(c.pricesJson, {time: 't', unit: 'ms', duplicates: 'error'}))
```
```json
[{"c": 44180.5, "time": "2024-01-02T00:00Z"}, {"c": 44210.0, "time": "2024-01-02T01:00Z"}]
```

Two shapes need a client: objects with a key per date, such as `{"2024-01-02": 101.5}`, and texts in which
the numbers are further inside, such as `{"data": {"prices": […]}}`.

### 2. Convert

**A small graph** takes one query. If a text cannot be read, the error tells why and nothing changes:

```cypher
MATCH (c:Coin) WHERE c.pricesJson IS NOT NULL
SET c.prices = ts.fromJson(c.pricesJson, {time: 't', unit: 'ms', duplicates: 'error'})
RETURN count(*) AS converted
```
```json
2
```

**A large graph** is better converted in batches, each in a transaction of its own. It can be stopped and
run again, as it takes only nodes without a series. Texts that cannot be read are listed, and the rest
is converted. Here are two more coins, one with a broken text:

```cypher
CREATE (:Coin {symbol: 'SOL', pricesJson: '[{"t": 1704153600000, "c": 101.5}]'}),
       (:Coin {symbol: 'BAD', pricesJson: '[{"t": 1704153600000, "c":'})
RETURN count(*) AS done
```
```json
1
```

```cypher
MATCH (c:Coin) WHERE c.pricesJson IS NOT NULL AND c.prices IS NULL
CALL (c) {
  SET c.prices = ts.fromJson(c.pricesJson, {time: 't', unit: 'ms', duplicates: 'error'})
} IN TRANSACTIONS OF 1 ROWS ON ERROR CONTINUE REPORT STATUS AS status
WITH c, status WHERE NOT status.committed
RETURN c.symbol, status.errorMessage
```
```json
["BAD", "RuntimeError: ts.fromJson(): invalid JSON at byte 25: EOF while parsing a value"]
```

* **`OF 1 ROWS`** suits long texts, and an error stops only its own node. With many short ones, `OF 100 ROWS`
  is faster, but an error then undoes its whole batch. Run it again with `OF 1 ROWS` for those
* **Drivers** must run this as an auto-commit query: `session.run`, not `execute_query` or a transaction

### 3. Check

These are the coins whose series is missing, or has not as many points as the text has times. The key is
`"t":` here; for lists of arrays, count `'],'` and leave out the `- 1`:

```cypher
MATCH (c:Coin) WHERE c.pricesJson IS NOT NULL
WITH c, size(split(c.pricesJson, '"t":')) - 1 AS expected
WHERE c.prices IS NULL OR size(c.prices) <> expected
RETURN c.symbol, expected, size(c.prices) AS points
```
```json
["BAD", 1, null]
```

Values need no check of their own: one that is not a number is an error in step 2, and so is a time that
comes twice. What can be missing is what `columns` left out. An integer beyond 2^53 loses digits. Texts
that are `null`, or `[]` without the option `columns`, give no series.

Correct what the check lists, or remove it:

```cypher
MATCH (c:Coin {symbol: 'BAD'}) DELETE c RETURN count(*) AS deleted
```
```json
1
```

### 4. Remove the text

Change the programs that read the text first, and take a [backup](Backup.md). Then:

```cypher
MATCH (c:Coin) WHERE c.prices IS NOT NULL AND c.pricesJson IS NOT NULL
CALL (c) { REMOVE c.pricesJson } IN TRANSACTIONS OF 100 ROWS
RETURN count(*) AS removed
```
```json
3
```

### Going back

`ts.toJson` writes the text again, for a program that still needs it or to undo the move:

```cypher
MATCH (c:Coin) WHERE c.prices IS NOT NULL
SET c.pricesJson = ts.toJson(c.prices, {shape: 'rows', time: 't', unit: 'ms'})
RETURN c.symbol, c.pricesJson ORDER BY c.symbol
```
```json
["BTC", "[{\"t\":1704153600000,\"c\":44180.5},{\"t\":1704157200000,\"c\":44210.0}]"]
["ETH", "[{\"t\":1704153600000,\"c\":2352.1},{\"t\":1704157200000,\"c\":null}]"]
["SOL", "[{\"t\":1704153600000,\"c\":101.5}]"]
```

The points are the same, but not every character: `44210` is `44210.0` now, and numbers that were strings
are numbers.

## Over HTTP and Bolt

**HTTP** writes a series as an object with `$type`, `times`, `columns` and, if it has one, `zone`. That
goes for MCP too, where [long ones are summaries](MCP.md). To send points, pass times as numbers with a
`unit` (the answer is shown without its `stats`):

```bash
curl -s -u admin:change-me http://127.0.0.1:7475/query -H 'Content-Type: application/json' -d '{
  "query": "MERGE (s:Stock {symbol: $symbol}) SET s.prices = ts.fromRows($rows, {unit: \"s\"}) RETURN s.prices AS prices",
  "params": {"symbol": "HTTP", "rows": [{"time": 1704186000, "close": 101.5}, {"time": 1704186060, "close": 102}]}
}'
```
```json
{"columns": ["prices"],
 "rows": [[{"$type": "series",
            "times": ["2024-01-02T09:00Z", "2024-01-02T09:01Z"],
            "columns": {"close": [101.5, 102.0]}}]]}
```

**Bolt** has no type for a series, so drivers get a map with the same `times`, `columns` and `zone`. The
times are date-times. In Python:

```python
from datetime import datetime, timezone
from neo4j import GraphDatabase

with GraphDatabase.driver("bolt://127.0.0.1:7687", auth=("admin", "change-me")) as driver:
    rows = [{"time": datetime(2024, 1, 2, 9, minute, tzinfo=timezone.utc), "close": close}
            for minute, close in [(0, 101.5), (1, 102.0), (2, None)]]
    driver.execute_query(
        "MERGE (s:Stock {symbol: $symbol}) SET s.prices = ts.fromRows($rows)", symbol="PY", rows=rows)

    records, _, _ = driver.execute_query(
        "MATCH (s:Stock {symbol: $symbol}) RETURN s.prices AS prices", symbol="PY")
    prices = records[0]["prices"]
    for time, close in zip(prices["times"], prices["columns"]["close"]):
        print(time.to_native().strftime("%H:%M"), close)
```
```text
09:00 101.5
09:01 102.0
09:02 None
```

In JavaScript, numbers are sent as floats, which are refused as times. Wrap them in `neo4j.int`:

```javascript
import neo4j from 'neo4j-driver'

const driver = neo4j.driver('bolt://127.0.0.1:7687', neo4j.auth.basic('admin', 'change-me'))
const rows = [[Date.UTC(2024, 0, 2, 9, 0), 101.5], [Date.UTC(2024, 0, 2, 9, 1), 102]]
await driver.executeQuery(
  "MERGE (s:Stock {symbol: $symbol}) SET s.prices = ts.fromRows($rows, {unit: 'ms'})",
  { symbol: 'JS', rows: rows.map(([time, close]) => ({ time: neo4j.int(time), close })) })

const { records } = await driver.executeQuery(
  'MATCH (s:Stock {symbol: $symbol}) RETURN s.prices AS prices', { symbol: 'JS' })
const { times, columns } = records[0].get('prices')
times.forEach((time, i) => console.log(time.toStandardDate().toISOString(), columns.close[i]))
await driver.close()
```
```text
2024-01-02T09:00:00.000Z 101.5
2024-01-02T09:01:00.000Z 102
```

* **Back again:** a map that a driver got makes the same series with
  `ts.create($p.times, $p.columns, {timezone: $p.zone})`
* **Ask for what you need.** Whole series can be long, so let the query cut or resample them
* **Long inputs:** a request may have 16 MB (`server.max_request_mb`). `ts.merge` puts parts together

## For AI agents

Agents that use the database [over MCP](MCP.md) need no help to find series. `get_schema` tells which
properties are series, with their columns, from when to when they go and how far apart their points are. The
instructions of the server name the functions to read them. A question such as "how did ACME do since January
3rd?" then takes one query, with the points of a part of the series, or fewer of them:

```cypher
MATCH (s:Stock {symbol: 'ACME'})
UNWIND ts.toRows(ts.resample(ts.range(s, 'prices', date('2024-01-03')), '1w')) AS week
RETURN toString(date(week.time)), week.close
```
```json
["2024-01-01", 103.0]
["2024-01-08", 108.0]
```

* **Whole series** of more than 16 values are shown to agents as a summary, so that a long one does not
  fill their context
* **A rollup** is a property as any other in the schema. With one per day, agents read a long history cheaply
* **Names help:** an agent knows only what properties and columns are called. `prices` with `close` and
  `volume` needs no explanation, `d1` with `v` does. If you store prices in different currencies, put the
  currency in another property of the node

## Limits

* **Numbers only.** Values are 64-bit floats or gaps. Integers beyond 2^53 lose digits. Texts, booleans and
  lists do not fit in a series
* **Times** are from 1677-09-21 to 2262-04-11, to the nanosecond, and each comes once
* **One writer at a time.** Transactions that change the graph wait for each other. Clients with many points
  should add them in batches
* **No index** looks into a series. `WHERE ts.last(s.prices).close > 100` reads every series that
  `MATCH` finds. If you search for such a value often, keep it as a property of its own as well
* **Not in lists:** a property holds a series, but no list of them. Use a property or a node for each

## Size and speed

A series is stored compressed ([details](Storage.md#time-series)). These are measurements of the same
data kept on a node in three ways: a price with two decimals and a volume for every minute, as a series, as
three lists (times, prices, volumes), and as the text of a JSON list of objects.

| Bytes per point in files | Series | Lists | JSON |
|---|---:|---:|---:|
| hybrid or persistent, 100,000 points | 4 | 27–29 | 40–42 |

| 100,000 points in memory, in ms | Series | Lists, in Cypher | JSON, read by the client | JSON with `ts.fromJson` |
|---|---:|---:|---:|---:|
| Write all | 18 | 14 | 31 | |
| Read 100 points from the middle | 0.006 | 76 | 93 | 28 |
| Price and volume per day | 0.4 | 100 | 92 | 28 |
| Rolling average of 20 points | 2.4 | 384 | 96 | 30 |

| Add one point, in ms (bytes of log) | Series | Lists | JSON, at the end of the text |
|---|---:|---:|---:|
| 1,000 points, hybrid | 0.02 (120 B) | 0.09 (27 KB) | 0.14 (39 KB) |
| 1,000 points, persistent | 0.17 (8 KB) | 0.5 (33 KB) | 0.13 (17 KB) |
| 100,000 points, hybrid | 0.02 (120 B) | 13 (2.7 MB) | 15 (3.9 MB) |
| 100,000 points, persistent | 0.12 (17 KB) | 83 (1.9 MB) | 15 (17 KB) |
| 1,000,000 points, hybrid | 0.05 (120 B) | 204 (27 MB) | 215 (39 MB) |
| 1,000,000 points, persistent | 0.26 (17 KB) | 1050 (19 MB) | 242 (17 KB) |

| Change a series with 1,000,000 points, in ms (bytes of log) | Hybrid | Persistent |
|---|---:|---:|
| Add 1 point with `ts.append` | 0.05 (120 B) | 0.26 (17 KB) |
| Add 100 points with `ts.append` | 0.07 (0.7 KB) | 0.14 (33 KB) |
| Remove the oldest 100 with `ts.deleteRange` | 0.04 (60 B) | 0.34 (25 KB) |
| Add 1 point with `SET` and `ts.merge` | 86 (4 MB) | 163 (4.1 MB) |

| Compute with whole series in memory, in ms | 10,000 points | 100,000 points |
|---|---:|---:|
| `s.prices * 2.5`, one column | 0.01 | 0.2 |
| One series plus another | 0.02 | 0.4 |
| `ts.asof` with ten times as many quotes, two columns | 0.3 | 4.8 |
| `ts.asFreq` where every tenth minute is missing | 0.7 | 7.6 |
| `ts.sumAll` of 100 series | 2.2 | 46 |
| The same by way of `ts.toRows`, `sum` and `ts.collect` | 944 | |

* **Reading and computing** is where series gain most, as nothing is parsed and no rows are made
* **Writing a whole series** takes a little longer than lists in memory and hybrid storage, as it is checked
  and compressed
* **Adding a point** with `ts.append` costs the same at any length, so a long history can stay in one
  series. `SET` writes all of a stored series to the log
* **Persistent storage** reads only the pages it needs for `ts.range(s, 'prices', $from, $to)` and
  `ts.slice(s.prices, $from, $to)`: 100 points take 0.07 ms out of 100,000 and 0.11 ms out of a million. All
  other functions read the whole series first, which takes 3 to 6 ms and about 37 ms. So cut first, then
  compute: `ts.rolling(ts.slice(s.prices, $from, $to), 20, 'avg')`. Other properties of the node are read
  without the series. In memory and hybrid storage it is there already
* **JSON text** in persistent storage logs little when points are added at its end, as only the changed
  pages are logged. The time still grows with the text, all of which is read and compared
* **Lists** suffer from being read in Cypher. A client that reads them whole computes faster than this,
  but has to receive all of them

Medians of 3 to 7 runs of `tsbench` (release build, 4 cores of a 2.1 GHz Xeon in a cloud machine, commits not
waiting for the disk, no network). To run it:

```bash
cargo run --release -p graphbuff --example tsbench -- --lengths 1000,100000,1000000
```

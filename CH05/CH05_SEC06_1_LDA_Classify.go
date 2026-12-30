//go:generate bash -c "rm -f CH05_SEC06_1_LDA_Classify*.png"
//go:generate gd -o CH05_SEC06_1_LDA_Classify.md CH05_SEC06_1_LDA_Classify.go

package main

import (
	"bufio"
	"compress/zlib"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	"io"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/kortschak/gd/show"
	drawimg "golang.org/x/image/draw"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat"
	"gonum.org/v1/gonum/stat/distmv"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/palette/moreland"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	dogWave := readPixels("../DATA/dogData_w.mat", "dog_wave")
	catWave := readPixels("../DATA/catData_w.mat", "cat_wave")
	uWave, vWave := centeredSVD(dogWave, catWave)

	/*{md}
	Gonum does not provide linear or quadratic discriminant analysis, but does
	provide what is needed for them. They are in the helper code below.

	The classifiers are trained with 60 dogs and 60 cats, using their loadings on the
	second and fourth modes. The bars show the classes given to another 20 dogs and
	then 20 cats, with one for a dog and minus one for a cat.

	Gonum's covariances are divided by one less than the number of points, but
	scikit-learn 1.10 divides by the number of points. This makes no difference to
	the linear classifier here, and very little to the quadratic one.
	*/

	truth := signs(20)
	train, test := trainTest(vWave, 1, 3)
	class := fitLinear(train).predict(test)
	fmt.Printf("Wavelet transforms: %.1f%% correct\n", 100-percentWrong(class, truth))
	show.PNG(drawClasses(class, vWave), "", "Classes given to the test images, and loadings of all the images, using wavelet transforms")

	/*{md}
	These are the two modes. The signs of singular vectors are arbitrary, so they may
	have light and dark exchanged when compared with other software.
	*/

	img := vgimg.New(16*vg.Centimeter, 8*vg.Centimeter)
	drawTiles(draw.New(img), 2, heatMap(square(mat.Col(nil, 1, uWave), 1)), heatMap(square(mat.Col(nil, 3, uWave), 1)))
	show.PNG(img.Image(), "", "")

	// Use the images in place of their wavelet transforms
	dog := readPixels("../DATA/dogData.mat", "dog")
	cat := readPixels("../DATA/catData.mat", "cat")
	_, v := centeredSVD(dog, cat)
	train, test = trainTest(v, 1, 3)
	class = fitLinear(train).predict(test)
	fmt.Printf("Images: %.1f%% correct\n", 100-percentWrong(class, truth))
	show.PNG(drawClasses(class, v), "", "Classes given to the test images, and loadings of all the images, without wavelet transforms")

	/*{md}
	Cross-validate using the images. The bars are the percentage of the test images
	that are given the wrong class, and the dotted line is their mean.

	The Python code takes images 60 to 139 as the cats, but the first 20 of these are
	dogs. It also counts each error twice. These are corrected here, so the errors
	are much smaller than those in the Python plot.
	*/

	rnd := rand.New(rand.NewSource(1))
	errs := make([]float64, 100)
	for i := range errs {
		r1, r2 := rnd.Perm(80), rnd.Perm(80)
		shuffled := mat.NewDense(160, 2, nil)
		for j := range 80 {
			shuffled.SetRow(j, []float64{v.At(r1[j], 1), v.At(r1[j], 3)})
			shuffled.SetRow(80+j, []float64{v.At(80+r2[j], 1), v.At(80+r2[j], 3)})
		}
		train, test := trainTest(shuffled, 0, 1)
		errs[i] = percentWrong(fitLinear(train).predict(test), truth)
	}
	mean := stat.Mean(errs, nil)
	fmt.Printf("Mean error: %.1f%%\n", mean)
	p := barPlot(errs, color.Gray{Y: 128}, 3)
	average := line([]float64{0, 99}, []float64{mean, mean}, color.RGBA{R: 255, A: 255})
	average.LineStyle.Width = 2
	average.LineStyle.Dashes = []vg.Length{2, 2}
	p.Add(average)
	img = vgimg.New(18*vg.Centimeter, 14*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	// Linear and quadratic discriminants for the wavelet transforms
	train, _ = trainTest(vWave, 1, 3)
	plots := []*plot.Plot{dogCatPlot(vWave), dogCatPlot(vWave)}

	lda := fitLinear(train)
	x := []float64{-0.15, 0.25}
	y := make([]float64, len(x))
	for i := range x {
		y[i] = -(lda.coef.AtVec(0)*x[i] + lda.intercept) / lda.coef.AtVec(1)
	}
	plots[0].Title.Text = "Linear"
	plots[0].Add(line(x, y, color.Black))

	qda := fitQuadratic(train)
	x = floats.Span(make([]float64, 81), -0.15, 0.25)
	y = floats.Span(make([]float64, 111), -0.3, 0.25)
	score := sample(x, y, func(x, y float64) float64 { return qda([]float64{x, y}) })
	plots[1].Title.Text = "Quadratic"
	plots[1].Add(plotter.NewContour(score, []float64{0}, nil))

	img = vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// readPixels returns the named matrix of bytes in the MAT-file at path. Each
// column is an image.
func readPixels(path, name string) *mat.Dense {
	const miUINT8 = 2
	rows, cols, data := readMAT(filepath.FromSlash(path), name, miUINT8)
	dst := mat.NewDense(rows, cols, nil)
	for i, v := range data {
		dst.Set(i%rows, i/rows, float64(v))
	}
	return dst
}

// readMAT returns the dimensions and column-major elements of the named matrix
// in the MATLAB 5 MAT-file at path. The elements are the little-endian bytes of
// the values, which must be stored as the given type.
func readMAT(path, name string, typ uint32) (rows, cols int, data []byte) {
	const (
		headerLen    = 128
		miMATRIX     = 14
		miCOMPRESSED = 15
	)

	f, err := os.Open(path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	r := bufio.NewReader(f)
	_, err = r.Discard(headerLen)
	if err != nil {
		log.Fatal(err)
	}

	for {
		var tag struct{ Type, Len uint32 }
		err := binary.Read(r, binary.LittleEndian, &tag)
		if err == io.EOF {
			log.Fatalf("no variable %s in %s", name, path)
		}
		if err != nil {
			log.Fatal(err)
		}
		variable := io.LimitReader(r, int64(tag.Len))
		elem := variable
		if tag.Type == miCOMPRESSED {
			elem, err = zlib.NewReader(variable)
			if err != nil {
				log.Fatal(err)
			}
			err = binary.Read(elem, binary.LittleEndian, &tag)
			if err != nil {
				log.Fatal(err)
			}
		}
		if tag.Type != miMATRIX {
			log.Fatalf("unexpected element type %d in %s", tag.Type, path)
		}

		readElement(elem) // Array flags.
		_, dims := readElement(elem)
		_, gotName := readElement(elem)
		if string(gotName) == name {
			gotType, data := readElement(elem)
			if gotType != typ || len(dims) != 8 {
				log.Fatalf("%s is not a matrix with element type %d", name, typ)
			}
			rows := int(binary.LittleEndian.Uint32(dims[:4]))
			cols := int(binary.LittleEndian.Uint32(dims[4:]))
			return rows, cols, data
		}

		_, err = io.Copy(io.Discard, variable)
		if err != nil {
			log.Fatal(err)
		}
	}
}

// readElement returns the type and data of the next MAT-file data element.
func readElement(r io.Reader) (typ uint32, data []byte) {
	var tag [8]byte
	_, err := io.ReadFull(r, tag[:])
	if err != nil {
		log.Fatal(err)
	}
	typ = binary.LittleEndian.Uint32(tag[:4])
	if n := typ >> 16; n != 0 {
		// Elements of up to four bytes are held in the tag.
		return typ & 0xffff, tag[4 : 4+n]
	}
	n := int(binary.LittleEndian.Uint32(tag[4:]))
	data = make([]byte, (n+7)/8*8) // Elements are padded to eight bytes.
	_, err = io.ReadFull(r, data)
	if err != nil {
		log.Fatal(err)
	}
	return typ, data[:n]
}

// centeredSVD returns the decomposition of the matrix with the columns of a
// followed by those of b, after subtracting the mean of all its elements.
func centeredSVD(a, b mat.Matrix) (u, v *mat.Dense) {
	var x mat.Dense
	x.Augment(a, b)
	r, c := x.Dims()
	mean := mat.Sum(&x) / float64(r*c)
	x.Apply(func(_, _ int, v float64) float64 { return v - mean }, &x)
	u, _, v = thinSVD(&x)
	return u, v
}

func thinSVD(a mat.Matrix) (u *mat.Dense, s []float64, v *mat.Dense) {
	var svd mat.SVD
	ok := svd.Factorize(a, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	u, v = new(mat.Dense), new(mat.Dense)
	svd.UTo(u)
	svd.VTo(v)
	return u, svd.Values(nil), v
}

// signs returns n ones followed by n minus ones, the labels for dogs and cats.
func signs(n int) []float64 {
	s := make([]float64, 2*n)
	for i := range s {
		s[i] = 1
		if i >= n {
			s[i] = -1
		}
	}
	return s
}

// trainTest returns the given columns of the rows of v for the first 60 dogs and
// 60 cats, and for the remaining 20 of each. The dogs are the first 80 rows.
func trainTest(v *mat.Dense, cols ...int) (train, test *mat.Dense) {
	train = mat.NewDense(120, len(cols), nil)
	test = mat.NewDense(40, len(cols), nil)
	for j, c := range cols {
		for i := range 60 {
			train.Set(i, j, v.At(i, c))
			train.Set(60+i, j, v.At(80+i, c))
		}
		for i := range 20 {
			test.Set(i, j, v.At(60+i, c))
			test.Set(20+i, j, v.At(140+i, c))
		}
	}
	return train, test
}

// linear is a classifier that uses the sign of coef·x + intercept.
type linear struct {
	coef      mat.VecDense
	intercept float64
}

// fitLinear returns the linear discriminant between the rows in the first half
// of x and those in the second half, which must be equal in number.
func fitLinear(x *mat.Dense) linear {
	muA, covA, muB, covB := halves(x)
	var pooled mat.SymDense
	pooled.AddSym(covA, covB)
	pooled.ScaleSym(0.5, &pooled)
	var chol mat.Cholesky
	ok := chol.Factorize(&pooled)
	if !ok {
		log.Fatal("covariance is not positive definite")
	}

	var l linear
	var diff, mid mat.VecDense
	diff.SubVec(muA, muB)
	mid.AddVec(muA, muB)
	err := chol.SolveVecTo(&l.coef, &diff)
	if err != nil {
		log.Fatal(err)
	}
	l.intercept = -mat.Dot(&l.coef, &mid) / 2
	return l
}

// predict returns the class, one or minus one, of each row of x.
func (l linear) predict(x *mat.Dense) []float64 {
	rows, _ := x.Dims()
	class := make([]float64, rows)
	for i := range class {
		class[i] = math.Copysign(1, mat.Dot(&l.coef, x.RowView(i))+l.intercept)
	}
	return class
}

// percentWrong returns the percentage of the elements of class that are not the
// same in truth.
func percentWrong(class, truth []float64) float64 {
	var n int
	for i, c := range class {
		if c != truth[i] {
			n++
		}
	}
	return 100 * float64(n) / float64(len(class))
}

// drawClasses draws the classes given to the test images, and the loadings of
// all the images on the modes used.
func drawClasses(class []float64, v *mat.Dense) image.Image {
	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 1, barPlot(class, mplBlue, 8), dogCatPlot(v))
	return img.Image()
}

// drawTiles draws the plots in p to dc as a grid with the given number of
// columns.
func drawTiles(dc draw.Canvas, cols int, p ...*plot.Plot) {
	tiles := draw.Tiles{
		Rows: (len(p) + cols - 1) / cols, Cols: cols,
		PadX: 5 * vg.Millimeter, PadY: 5 * vg.Millimeter,
	}
	for i, p := range p {
		p.Draw(tiles.At(dc, i%cols, i/cols))
	}
}

// barPlot returns a plot of the values in v against their indices.
func barPlot(v []float64, col color.Color, width vg.Length) *plot.Plot {
	bars, err := plotter.NewBarChart(plotter.Values(v), width)
	if err != nil {
		log.Fatal(err)
	}
	bars.Color = col
	bars.LineStyle.Width = 0
	p := plot.New()
	p.Add(bars)
	p.X.Min, p.X.Max = -1, float64(len(v)) // Leave room for the bars at the ends.
	return p
}

var mplBlue = color.RGBA{R: 31, G: 119, B: 180, A: 255}

// dogCatPlot returns a plot of columns 1 and 3 of v, with dogs in green and cats
// in magenta.
func dogCatPlot(v *mat.Dense) *plot.Plot {
	p := plot.New()
	p.Add(
		scatter(columns(v, 0, 80, 1, 3), green, 3.5, outlined{}),
		scatter(columns(v, 80, 160, 1, 3), magenta, 3.5, outlined{}),
	)
	return p
}

// columns returns the elements of rows from up to to of a, using columns i and j
// as the x and y values.
func columns(a mat.Matrix, from, to, i, j int) plotter.XYs {
	xy := make(plotter.XYs, 0, to-from)
	for r := from; r < to; r++ {
		xy = append(xy, plotter.XY{X: a.At(r, i), Y: a.At(r, j)})
	}
	return xy
}

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
}

var (
	green   = color.RGBA{G: 255, B: 51, A: 255}
	magenta = color.RGBA{R: 230, B: 255, A: 255}
)

// outlined is a glyph that is a filled circle with a black edge.
type outlined struct{}

var _ draw.GlyphDrawer = outlined{}

func (outlined) DrawGlyph(c *draw.Canvas, sty draw.GlyphStyle, pt vg.Point) {
	c.SetColor(sty.Color)
	draw.CircleGlyph{}.DrawGlyph(c, sty, pt)
	sty.Color = color.Black
	draw.RingGlyph{}.DrawGlyph(c, sty, pt)
}

// heatMap returns a plot of the elements of a with the first row at the top.
func heatMap(a mat.Matrix) *plot.Plot {
	colors := moreland.BlackBody().Palette(256).Colors()
	lo, hi := mat.Min(a), mat.Max(a)
	r, c := a.Dims()
	img := image.NewRGBA(image.Rect(0, 0, c, r))
	for i := range r {
		for j := range c {
			img.Set(j, i, colors[int(255*(a.At(i, j)-lo)/(hi-lo))])
		}
	}
	p := plot.New()
	p.HideAxes()
	// Enlarge the image first, since pixels are blurred when it is drawn.
	p.Add(plotter.NewImage(scaled(img, 640), 0, 0, float64(c), float64(r)))
	return p
}

func scaled(img image.Image, max int) image.Image {
	rect := img.Bounds()
	dx, dy := rect.Dx(), rect.Dy()
	switch {
	case dx < dy:
		dx, dy = dx*max/dy, max
	case dy < dx:
		dx, dy = max, dy*max/dx
	default:
		dx, dy = max, max
	}
	scaled := image.NewRGBA(image.Rect(0, 0, dx, dy))
	drawimg.NearestNeighbor.Scale(scaled, scaled.Bounds(), img, rect, drawimg.Over, nil)
	return scaled
}

// square returns the square image held in the column-major pixels in v, keeping
// one of every step rows and columns.
func square(v []float64, step int) *mat.Dense {
	n := int(math.Sqrt(float64(len(v))))
	dst := mat.NewDense(n/step, n/step, nil)
	dst.Apply(func(i, j int, _ float64) float64 { return v[j*step*n+i*step] }, dst)
	return dst
}

func line(x, y []float64, col color.Color) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	return l
}

func slicesToXYs(x, y []float64) plotter.XYs {
	if len(x) != len(y) {
		log.Fatalf("mismatched data lengths %d != %d", len(x), len(y))
	}
	xy := make(plotter.XYs, len(x))
	for i := range x {
		xy[i] = plotter.XY{X: x[i], Y: y[i]}
	}
	return xy
}

// fitQuadratic returns the quadratic discriminant between the rows in the first
// half of x and those in the second half, which must be equal in number. It is
// the logarithm of the ratio of the densities of the normal distributions with
// the means and covariances of the halves, and is positive for the first half.
func fitQuadratic(x *mat.Dense) func(pt []float64) float64 {
	muA, covA, muB, covB := halves(x)
	a, okA := distmv.NewNormal(muA.RawVector().Data, covA, nil)
	b, okB := distmv.NewNormal(muB.RawVector().Data, covB, nil)
	if !okA || !okB {
		log.Fatal("covariance is not positive definite")
	}
	return func(pt []float64) float64 { return a.LogProb(pt) - b.LogProb(pt) }
}

// halves returns the means and covariances of the rows in the first and second
// halves of x.
func halves(x *mat.Dense) (muA *mat.VecDense, covA *mat.SymDense, muB *mat.VecDense, covB *mat.SymDense) {
	rows, cols := x.Dims()
	moments := func(x mat.Matrix) (*mat.VecDense, *mat.SymDense) {
		mu := mat.NewVecDense(cols, nil)
		for j := range cols {
			mu.SetVec(j, stat.Mean(mat.Col(nil, j, x), nil))
		}
		var cov mat.SymDense
		stat.CovarianceMatrix(&cov, x, nil)
		return mu, &cov
	}
	muA, covA = moments(x.Slice(0, rows/2, 0, cols))
	muB, covB = moments(x.Slice(rows/2, rows, 0, cols))
	return muA, covA, muB, covB
}

// sample returns the values of f at each combination of x and y.
func sample(x, y []float64, f func(x, y float64) float64) grid {
	z := mat.NewDense(len(y), len(x), nil)
	z.Apply(func(i, j int, _ float64) float64 { return f(x[j], y[i]) }, z)
	return grid{x: x, y: y, z: z}
}

// grid is a function of two variables sampled at evenly spaced points. There is
// a row of z for each y and a column for each x.
type grid struct {
	x, y []float64
	z    *mat.Dense
}

var _ plotter.GridXYZ = grid{}

func (g grid) Dims() (c, r int)   { return len(g.x), len(g.y) }
func (g grid) Z(c, r int) float64 { return g.z.At(r, c) }
func (g grid) X(c int) float64    { return g.x[c] }
func (g grid) Y(r int) float64    { return g.y[r] }

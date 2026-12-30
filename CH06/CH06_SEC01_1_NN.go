//go:generate bash -c "rm -f CH06_SEC01_1_NN*.png"
//go:generate gd -o CH06_SEC01_1_NN.md CH06_SEC01_1_NN.go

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
	"os"
	"path/filepath"

	"github.com/kortschak/gd/show"
	drawimg "golang.org/x/image/draw"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	// dogs vs. cats
	dogWave := readPixels("../DATA/dogData_w.mat", "dog_wave")
	catWave := readPixels("../DATA/catData_w.mat", "cat_wave")

	pixels, _ := dogWave.Dims()
	var train, test mat.Dense
	train.Augment(dogWave.Slice(0, pixels, 0, 60), catWave.Slice(0, pixels, 0, 60))
	test.Augment(dogWave.Slice(0, pixels, 60, 80), catWave.Slice(0, pixels, 60, 80))
	label := mat.NewVecDense(120, signs(60))
	truth := signs(20)

	/*{md}
	The network has a single layer, with one weight for each pixel and an output that
	is one for a dog and minus one for a cat. There are more weights than images, so
	many choices of weights give every training image its correct label.
	`mat.VecDense.SolveVec` finds the smallest of them, which is the same as
	multiplying the labels by the pseudo-inverse of the images in the Python code.
	*/

	var a mat.VecDense
	err := a.SolveVec(train.T(), label)
	if err != nil {
		log.Fatal(err)
	}
	testLabels := classify(&a, &test, 0)
	fmt.Printf("Least squares: %d of 40 test images correct\n", correct(testLabels, truth))

	/*{md}
	Gonum does not provide the lasso, so it is implemented by coordinate descent in
	the helper code below.

	Like scikit-learn's `Lasso`, it also fits an intercept. The Python code leaves the
	intercept out when it finds the labels of the test images, and the labels plotted
	here do the same. With the intercept, the network does better than the plot
	suggests.
	*/

	weights, intercept := lasso(mat.DenseCopyOf(train.T()), label, 1)
	aLasso := mat.NewVecDense(pixels, weights)
	testLabelsLasso := classify(aLasso, &test, 0)
	fmt.Printf("Lasso:         %d of 40 test images correct\n", correct(testLabelsLasso, truth))
	fmt.Printf("Lasso with its intercept of %.3f: %d of 40 test images correct\n",
		intercept, correct(classify(aLasso, &test, intercept), truth))
	fmt.Printf("Lasso weights that are not zero: %d of %d\n", pixels-floats.Count(isZero, weights), pixels)

	/*{md}
	From the top, these are the labels given to the test images and the weights of the
	least squares network, and then the same for the lasso. The first 20 test images
	are dogs and the others are cats.
	*/

	img := vgimg.New(20*vg.Centimeter, 20*vg.Centimeter)
	drawTiles(draw.New(img), 1,
		barPlot(testLabels, mplBlue, 8), barPlot(a.RawVector().Data, mplBlue, 0.5),
		barPlot(testLabelsLasso, mplBlue, 8), barPlot(weights, mplBlue, 0.5),
	)
	show.PNG(img.Image(), "", "")

	/*{md}
	These are the weights of the least squares network on the left, and the lasso on
	the right, arranged as they are in the images. Positive weights are lighter. The
	Python code shows them reversed from left to right.
	*/

	img = vgimg.New(20*vg.Centimeter, 10*vg.Centimeter)
	drawTiles(draw.New(img), 2, grayMap(square(a.RawVector().Data, 1)), grayMap(square(weights, 1)))
	show.PNG(img.Image(), "", "")

	/*{md}
	The Python code ends with a note that a version of MATLAB's `patternnet` is to be
	implemented, so that part of the book's example is not included here either.
	*/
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

// classify returns the sign of weights·x + intercept for each column x of images.
func classify(weights mat.Vector, images *mat.Dense, intercept float64) []float64 {
	_, n := images.Dims()
	labels := make([]float64, n)
	for i := range labels {
		labels[i] = math.Copysign(1, mat.Dot(weights, images.ColView(i))+intercept)
	}
	return labels
}

// correct returns the number of labels that are the same in truth.
func correct(labels, truth []float64) int {
	var n int
	for i, l := range labels {
		if l == truth[i] {
			n++
		}
	}
	return n
}

// lasso returns the x and intercept that minimize
//
//	|a*x + intercept - b|₂²/(2n) + alpha*|x|₁
//
// where n is the number of rows in a. This is the function minimized by
// scikit-learn's Lasso.
func lasso(a *mat.Dense, b *mat.VecDense, alpha float64) (x []float64, intercept float64) {
	const (
		tol     = 1e-10
		maxIter = 10000
	)

	// Center the data so that the intercept can be found separately.
	rows, cols := a.Dims()
	features := make([][]float64, cols)
	means := make([]float64, cols)
	for j := range features {
		features[j] = mat.Col(nil, j, a)
		means[j] = stat.Mean(features[j], nil)
		floats.AddConst(-means[j], features[j])
	}
	resid := mat.Col(nil, 0, b)
	bMean := stat.Mean(resid, nil)
	floats.AddConst(-bMean, resid)

	x = make([]float64, cols)
	for i := 0; i < maxIter; i++ {
		var change float64
		for j, f := range features {
			// Find the best value for x[j] with the others fixed.
			norm := floats.Dot(f, f)
			v := shrink(floats.Dot(f, resid)+norm*x[j], alpha*float64(rows)) / norm
			floats.AddScaled(resid, x[j]-v, f)
			change = math.Max(change, math.Abs(v-x[j]))
			x[j] = v
		}
		if change < tol {
			return x, bMean - floats.Dot(means, x)
		}
	}
	log.Fatalf("lasso did not converge for alpha=%v", alpha)
	return nil, 0
}

// shrink returns x moved towards zero by tau, stopping at zero.
func shrink(x, tau float64) float64 {
	if math.Abs(x) <= tau {
		return 0
	}
	return x - math.Copysign(tau, x)
}

func isZero(x float64) bool { return x == 0 }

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

// grayMap returns a plot of the elements of a with the first row at the top. The
// smallest is black and the largest is white.
func grayMap(a mat.Matrix) *plot.Plot {
	lo, hi := mat.Min(a), mat.Max(a)
	r, c := a.Dims()
	img := image.NewGray(image.Rect(0, 0, c, r))
	for i := range r {
		for j := range c {
			img.SetGray(j, i, color.Gray{Y: uint8(255 * (a.At(i, j) - lo) / (hi - lo))})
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
